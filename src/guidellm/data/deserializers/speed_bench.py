from __future__ import annotations

import importlib.util
import json
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx2
from datasets import Dataset
from datasets import load_dataset as hf_load_dataset
from transformers import PreTrainedTokenizerBase

from guidellm.data.deserializers._benchmark_common import (
    build_multi_turn_dataset,
    build_single_turn_dataset,
    normalize_turns,
)
from guidellm.data.deserializers.deserializer import (
    DataNotSupportedError,
    DatasetDeserializer,
    DatasetDeserializerFactory,
)
from guidellm.logger import logger
from guidellm.schemas.data.deserializers.speed_bench import (
    HF_TOKEN_ENV_VAR,
    SPEED_BENCH_CONFIGS,
    SpeedBenchDataArgs,
    categories_for_config,
)

__all__ = ["SpeedBenchDatasetDeserializer"]

# Pinned so the manifest rows -- and therefore the source URLs the vendored
# resolver fetches -- cannot change under a run. Matches the revision AIPerf
# pins; the resolver needs v1.1 source references for HLE/StackSelect prompts.
SPEED_BENCH_REVISION = "fa4e669bee2a4393c56aa8ed05a7c667897f9590"

# Placeholder emitted by nvidia/SPEED-Bench for rows whose source dataset does
# not permit redistribution; present until the resolver fills in the real text.
TURNS_PLACEHOLDER = (
    "FULL BENCHMARK DATA SHOULD BE FETCHED FROM THE SOURCE USING SPECDEC_BENCH"
)

HLE_ACCESS_URL = "https://huggingface.co/datasets/cais/hle"
_GATED_SOURCE = "cais/hle"

# Lightweight, fixed HTTPS endpoint used to confirm the resolved token actually
# grants access to the gated source before the (multi-GB) download begins. The
# auth-check endpoint returns the caller's access status without transferring any
# dataset content. Pinned to a literal URL with TLS verification and no
# redirects so a credential is only ever sent to Hugging Face itself.
HF_AUTH_CHECK_URL = f"https://huggingface.co/api/datasets/{_GATED_SOURCE}/auth-check"
_PREFLIGHT_TIMEOUT_SECONDS = 10.0

# Hosts the published dataset legitimately sources prompt text from. Row
# ``source`` values drive what the vendored resolver fetches, so anything
# outside this set is refused before a request is made.
_ALLOWED_SOURCE_HOSTS = frozenset(
    {
        "huggingface.co",
        "raw.githubusercontent.com",
        "github.com",
        "opencompass.openxlab.space",
        "www.gutenberg.org",
    }
)

_CONFIG_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def _cache_root() -> Path:
    """Where resolved SPEED-Bench configs are cached.

    Honors ``GUIDELLM_DATASET_CACHE_DIR`` and otherwise falls back to
    ``~/.cache/guidellm``. The resolved config is large (several GB of source
    downloads land in the HuggingFace cache; the JSONL written here is small).
    """
    base = os.environ.get("GUIDELLM_DATASET_CACHE_DIR")
    root = Path(base) if base else Path.home() / ".cache" / "guidellm"
    return root / "speed-bench" / "v1.1"


@DatasetDeserializerFactory.register(["speed_bench", "speedbench", "speed-bench"])
class SpeedBenchDatasetDeserializer(DatasetDeserializer):
    """Deserializer for nvidia/SPEED-Bench with full source resolution.

    Mirrors AIPerf's SPEED-Bench support: resolve the published placeholder rows
    by running the vendored upstream prepare script against the original source
    datasets, cache the resolved config, filter by category, and emit single- or
    multi-turn conversations. A pre-resolved JSONL can be supplied via ``source``
    to skip resolution.
    """

    def __call__(
        self,
        config: SpeedBenchDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> Dataset:
        _ = (processor_factory, random_seed)

        if config.source:
            rows = self._read_rows(Path(config.source))
            self._reject_unresolved(str(config.source), rows)
        else:
            self._validate_config_name(config.config)
            # Validate the category against the split BEFORE the (expensive,
            # multi-GB) resolve, so a typo fails in a second with the valid list
            # rather than after a long download.
            self._validate_category(config.config, config.category)
            cache_path = self.cache_path_for(
                config.config, category=config.category, samples=config.samples
            )
            if not cache_path.exists():
                # Resolve the credential and confirm gated-source access BEFORE
                # the expensive download, so a missing/invalid/unauthorized
                # token fails in a second rather than mid-resolve. A complete
                # cached config (handled above) skips this entirely.
                try:
                    hf_token = config.resolve_hf_token() or self._cached_hf_token()
                except ValueError as err:
                    raise DataNotSupportedError(str(err)) from err
                # Deliberate: the gated-source (cais/hle) access check runs
                # UNCONDITIONALLY, even for a small samples=N slice whose rows
                # happen to be self-contained and would trigger no HLE download.
                # Rationale: (1) it matches AIPerf's always-require-token stance;
                # (2) it keeps behavior stable regardless of where the sampled
                # rows fall or how SPEED-Bench reorders rows across revisions;
                # (3) the check is a single lightweight request, so the cost of
                # being unconditional is negligible. Making it conditional on the
                # sliced manifest actually referencing cais/hle is a possible
                # future refinement (it would let fully self-contained slices run
                # with no token) but is intentionally not done here.
                self._preflight_hf_access(hf_token)
                cache_path = self.resolve_config(
                    config.config,
                    hf_dataset_name=config.hf_dataset_name,
                    hf_split=config.hf_split,
                    revision=config.revision or SPEED_BENCH_REVISION,
                    hf_token=hf_token,
                    category=config.category,
                    samples=config.samples,
                )
            rows = self._read_rows(cache_path)
            self._reject_unresolved(config.config, rows)

        return self._to_dataset(rows, config)

    # -- normalization ------------------------------------------------------

    def _to_dataset(
        self, rows: list[dict[str, Any]], config: SpeedBenchDataArgs
    ) -> Dataset:
        total = 0
        single: list[str] = []
        multi: list[list[str]] = []

        for row in rows:
            total += 1
            if config.category and row.get("category") != config.category:
                continue
            if config.samples >= 0 and max(len(single), len(multi)) >= config.samples:
                break

            turns = normalize_turns(
                message.get("content", "") for message in row.get("messages", [])
            )
            if not turns:
                continue
            if config.multi_turn:
                multi.append(turns)
            else:
                single.append(turns[0])

        if config.category and not single and not multi:
            known = categories_for_config(config.config)
            hint = (
                f" Valid categories for this split: {', '.join(known)}."
                if known
                else ""
            )
            raise DataNotSupportedError(
                f"SPEED-Bench category {config.category!r} matched none of the "
                f"{total} rows in config {config.config!r}.{hint}"
            )

        source_name = f"speed_bench:{config.config}"
        if config.multi_turn:
            return build_multi_turn_dataset(multi, source_name=source_name)
        return build_single_turn_dataset(single, source_name=source_name)

    # -- resolution ---------------------------------------------------------

    @classmethod
    def cache_path_for(
        cls, config: str, *, category: str | None = None, samples: int = -1
    ) -> Path:
        """Return the cache path for a (possibly capped) SPEED-Bench request.

        The full-config resolution (every row, all categories) is cached under
        the bare config name and shared across category views, so a per-category
        sweep resolves the sources only once. A capped request (``samples`` > 0)
        resolves only a slice of the manifest -- and, when a ``category`` is set,
        only that category's rows -- so it is cached under a distinct,
        self-describing name. This guarantees a truncated slice is never served
        as, or overwritten onto, the complete config.
        """
        cls._validate_config_name(config)
        if samples > 0:
            suffix = f"__n{samples}"
            if category:
                suffix = f"__cat-{category}{suffix}"
            return _cache_root() / f"{config}{suffix}.jsonl"
        return _cache_root() / f"{config}.jsonl"

    @classmethod
    def resolve_config(
        cls,
        config: str,
        *,
        hf_dataset_name: str = "nvidia/SPEED-Bench",
        hf_split: str = "test",
        revision: str = SPEED_BENCH_REVISION,
        hf_token: str | None = None,
        category: str | None = None,
        samples: int = -1,
    ) -> Path:
        """Resolve ``config``'s prompt text and cache it; return the cache path.

        :param hf_token: Optional Hugging Face token used to load the manifest
            and gated source datasets. When provided it is also exported to the
            environment for the duration of resolution so the vendored prepare
            script's loaders (which read the ambient Hugging Face credential)
            can reach gated sources; the prior environment is restored on exit.
            The raw token is never logged or serialized.
        :param category: When set together with a positive ``samples``, only
            rows of this category are resolved.
        :param samples: When greater than 0, resolve only the first ``samples``
            matching manifest rows so that only the source datasets those rows
            reference are downloaded. ``-1`` resolves the whole config.
        :raises DataNotSupportedError: If resolver dependencies are missing, a
            source host is untrusted, resolution fails, or rows remain
            unresolved after running the prepare script.
        """
        prepare = cls._import_resolver()

        cache_path = cls.cache_path_for(config, category=category, samples=samples)
        _cache_root().mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".jsonl.{os.getpid()}.partial")

        with cls._hf_token_env(hf_token):
            return cls._resolve_config_body(
                config,
                prepare=prepare,
                hf_dataset_name=hf_dataset_name,
                hf_split=hf_split,
                revision=revision,
                hf_token=hf_token,
                cache_path=cache_path,
                tmp_path=tmp_path,
                category=category,
                samples=samples,
            )

    @classmethod
    def _resolve_config_body(
        cls,
        config: str,
        *,
        prepare: Any,
        hf_dataset_name: str,
        hf_split: str,
        revision: str,
        hf_token: str | None,
        cache_path: Path,
        tmp_path: Path,
        category: str | None = None,
        samples: int = -1,
    ) -> Path:
        try:
            dataset = hf_load_dataset(
                hf_dataset_name,
                config,
                split=hf_split,
                revision=revision,
                token=hf_token,
            )
            if not isinstance(dataset, Dataset):
                raise DataNotSupportedError(
                    f"Expected a single-split Dataset for SPEED-Bench config "
                    f"{config!r}, got {type(dataset).__name__}."
                )
            cls._reject_untrusted_sources(dataset)
            dataset = cls._limit_manifest(
                dataset, category=category, samples=samples
            )
            dataset = prepare._resolve_external_data(dataset, config)  # noqa: SLF001
            dataset = dataset.map(
                lambda example: {
                    "messages": [
                        {"role": "user", "content": turn} for turn in example["turns"]
                    ]
                },
                remove_columns=["turns"],
            )
            dataset.to_json(str(tmp_path))
            rows = cls._read_rows(tmp_path)
            cls._reject_unresolved(config, rows, delete=tmp_path)
            tmp_path.replace(cache_path)
        except DataNotSupportedError:
            raise
        except Exception as err:
            raise DataNotSupportedError(
                cls._resolution_failed_message(config, err)
            ) from err
        finally:
            tmp_path.unlink(missing_ok=True)

        return cache_path

    @staticmethod
    def _limit_manifest(
        dataset: Dataset, *, category: str | None, samples: int
    ) -> Dataset:
        """Narrow the manifest to the rows a capped request will actually use.

        The vendored resolver downloads each referenced source dataset in full
        the first time any row points at it, so the cost of resolution scales
        with how many distinct sources the selected rows touch. When
        ``samples`` > 0, only the first ``samples`` matching rows are needed, so
        slicing the manifest here -- before resolution -- avoids fetching the
        sources referenced only by the discarded rows. When a ``category`` is
        set it is applied first so the slice is drawn from that category.
        ``samples`` <= 0 resolves the whole manifest unchanged.

        :param dataset: The loaded SPEED-Bench manifest.
        :param category: Optional category to restrict the slice to.
        :param samples: Row cap; ``-1`` (or any value <= 0) means no cap.
        :return: The original dataset, or a filtered/truncated view of it.
        """
        if samples <= 0:
            return dataset
        if category and "category" in (dataset.column_names or []):
            dataset = dataset.filter(
                lambda row: row.get("category") == category
            )
        limit = min(samples, len(dataset))
        return dataset.select(range(limit))

    # -- hugging face auth --------------------------------------------------

    @staticmethod
    @contextmanager
    def _hf_token_env(hf_token: str | None) -> Iterator[None]:
        """Temporarily export ``hf_token`` as ``HF_TOKEN`` for the vendored loaders.

        The vendored prepare script loads source datasets via ``load_dataset``
        with no explicit ``token`` argument, so it reads the ambient Hugging
        Face credential. When the user supplies a token inline or via file, it
        is not in the environment; export it here so gated sources resolve, then
        restore the previous value (including unsetting it when there was none)
        so the process environment is left untouched.
        """
        if not hf_token:
            yield
            return
        sentinel = object()
        previous: str | object = os.environ.get(HF_TOKEN_ENV_VAR, sentinel)
        os.environ[HF_TOKEN_ENV_VAR] = hf_token
        try:
            yield
        finally:
            if previous is sentinel:
                os.environ.pop(HF_TOKEN_ENV_VAR, None)
            else:
                os.environ[HF_TOKEN_ENV_VAR] = previous  # type: ignore[assignment]

    @staticmethod
    def _cached_hf_token() -> str | None:
        """Return a cached ``huggingface-cli login`` token, if one is available.

        Resolution via :meth:`SpeedBenchDataArgs.resolve_hf_token` already covers
        the inline token, token file, and ``HF_TOKEN`` env var. This fills the
        remaining documented path -- a credential stored by ``huggingface-cli
        login`` -- using ``huggingface_hub`` (already a transitive dependency).
        Best-effort: any failure yields ``None`` so the preflight simply reports
        missing credentials rather than crashing.
        """
        try:
            from huggingface_hub import get_token  # noqa: PLC0415
        except ImportError:
            return None
        try:
            token = get_token()
        except Exception:  # noqa: BLE001 - never let token discovery break a run
            return None
        return token.strip() if token and token.strip() else None

    @classmethod
    def _preflight_hf_access(cls, hf_token: str | None) -> None:
        """Confirm the token grants access to the gated source before downloading.

        A valid token alone does not establish access to a gated repository: the
        user must also have accepted the dataset's terms. This performs a single
        lightweight auth-check request (no dataset content is transferred) and
        distinguishes the failure modes:

        * ``200`` -- access granted; resolution may proceed.
        * ``401`` -- missing or invalid/expired credentials.
        * ``403`` -- authenticated but not authorized (terms not accepted).
        * ``429`` / ``5xx`` / transport errors -- transient; logged and allowed
          to proceed, since resolution will surface a definitive error if the
          source is genuinely unreachable.

        :raises DataNotSupportedError: On a definitive authentication or
            authorization failure (``401``/``403``) or an unexpected status.
        """
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
        try:
            # Explicit, fixed HTTPS destination with TLS verification on, bounded
            # timeout, and no redirects so a credential only ever reaches
            # Hugging Face itself.
            with httpx2.Client(
                timeout=_PREFLIGHT_TIMEOUT_SECONDS,
                follow_redirects=False,
                verify=True,
            ) as client:
                response = client.get(HF_AUTH_CHECK_URL, headers=headers)
        except httpx2.HTTPError as err:
            # Transport failure (DNS, connect, timeout). Do not block the run on
            # a flaky preflight; resolution itself will fail clearly if the gated
            # source is truly unreachable. The token is not included in the log.
            logger.warning(
                "SPEED-Bench could not reach the Hugging Face access-check "
                "endpoint ({}): {}. Proceeding; resolution will fail if the "
                "gated source {} is inaccessible.",
                HF_AUTH_CHECK_URL,
                err,
                _GATED_SOURCE,
            )
            return

        status = response.status_code
        if status == HTTPStatus.OK:
            return
        if status in (HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN):
            raise DataNotSupportedError(cls._access_denied_message(status, hf_token))
        transient = (
            status == HTTPStatus.TOO_MANY_REQUESTS
            or status >= HTTPStatus.INTERNAL_SERVER_ERROR
        )
        if transient:
            logger.warning(
                "SPEED-Bench Hugging Face access check returned HTTP {} "
                "(transient). Proceeding; resolution will fail if {} is "
                "inaccessible.",
                status,
                _GATED_SOURCE,
            )
            return
        raise DataNotSupportedError(
            f"Unexpected HTTP {status} from the Hugging Face access check for "
            f"{_GATED_SOURCE}. Verify access at {HLE_ACCESS_URL} and retry."
        )

    @staticmethod
    def _access_denied_message(status: int, hf_token: str | None) -> str:
        """Build an actionable, token-free message for a 401/403 preflight."""
        if status == HTTPStatus.UNAUTHORIZED:
            if not hf_token:
                return (
                    f"No Hugging Face token found, but SPEED-Bench needs access "
                    f"to the gated source {_GATED_SOURCE}. Provide a token via "
                    f"'--data kind=speed_bench,...,hf_token=hf_...', a token file "
                    f"('hf_token_file=/path'), the {HF_TOKEN_ENV_VAR} environment "
                    f"variable, or 'huggingface-cli login'. Then accept the terms "
                    f"at {HLE_ACCESS_URL} (approval is automatic, granted per "
                    f"user) and retry."
                )
            return (
                f"The provided Hugging Face token was rejected (HTTP 401) when "
                f"checking access to the gated source {_GATED_SOURCE}. The token "
                f"is likely invalid or expired. Supply a current, scoped "
                f"read-only token and retry."
            )
        # 403: authenticated but not authorized for the gated repo.
        return (
            f"The Hugging Face token is valid but is not authorized for the "
            f"gated source {_GATED_SOURCE} (HTTP 403). Accept the dataset terms "
            f"at {HLE_ACCESS_URL} (approval is automatic, granted per user, not "
            f"per organization) with the same account, then retry."
        )

    @staticmethod
    def _import_resolver() -> Any:
        """Import the vendored resolver, checking its optional dependencies first.

        ``pandas`` and ``tiktoken`` are only needed for SPEED-Bench resolution,
        so they are an optional install rather than a core GuideLLM dependency.
        The vendored module is imported lazily so the rest of GuideLLM never
        pays for it.
        """
        missing = [
            name
            for name in ("numpy", "pandas", "tiktoken")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            raise DataNotSupportedError(
                f"Resolving SPEED-Bench requires the optional packages "
                f"{', '.join(missing)}. Install them with "
                f"'pip install guidellm[speed-bench]' (or 'pip install pandas "
                f"tiktoken'), or point --data at a pre-resolved JSONL via "
                f"source=<path>."
            )
        from guidellm.data.deserializers.vendor import (  # noqa: PLC0415
            speed_bench_prepare,
        )

        return speed_bench_prepare

    # -- validation ---------------------------------------------------------

    @staticmethod
    def _validate_config_name(config: str) -> None:
        if not _CONFIG_NAME_RE.fullmatch(config):
            raise DataNotSupportedError(
                f"Invalid SPEED-Bench config {config!r}. Expected a bare config "
                f"name such as 'qualitative' or 'throughput_1k' (letters, "
                f"digits, underscores and hyphens only)."
            )
        if config not in SPEED_BENCH_CONFIGS:
            raise DataNotSupportedError(
                f"Unknown SPEED-Bench config {config!r}. Valid configs: "
                f"{', '.join(SPEED_BENCH_CONFIGS)}."
            )

    @staticmethod
    def _validate_category(config: str, category: str | None) -> None:
        """Reject an unknown category before the expensive resolve.

        The qualitative and throughput splits have different category names, so
        a category valid for one split is a typo for another. Checking here
        turns a wasted multi-GB download into an immediate, actionable error.
        """
        if not category:
            return
        known = categories_for_config(config)
        if known and category not in known:
            raise DataNotSupportedError(
                f"Unknown SPEED-Bench category {category!r} for config "
                f"{config!r}. Valid categories for this split: "
                f"{', '.join(known)}."
            )

    @classmethod
    def _reject_untrusted_sources(cls, dataset: Dataset) -> None:
        column_names = dataset.column_names
        if "source" not in column_names:
            return
        offenders: set[str] = set()
        for source in dataset["source"]:
            if not source:
                continue
            host = urlparse(str(source)).netloc.split("@")[-1].split(":")[0]
            if host and host not in _ALLOWED_SOURCE_HOSTS:
                offenders.add(host)
        if offenders:
            raise DataNotSupportedError(
                f"SPEED-Bench rows reference unexpected source hosts: "
                f"{', '.join(sorted(offenders))}. Resolution fetches prompt text "
                f"from each row's source, so GuideLLM refuses hosts outside the "
                f"published set ({', '.join(sorted(_ALLOWED_SOURCE_HOSTS))})."
            )

    @classmethod
    def _reject_unresolved(
        cls, config: str, rows: list[dict[str, Any]], *, delete: Path | None = None
    ) -> None:
        unresolved = sum(1 for row in rows if cls._has_placeholder(row))
        if not unresolved:
            return
        if delete is not None:
            delete.unlink(missing_ok=True)
        raise DataNotSupportedError(
            f"SPEED-Bench '{config}': {unresolved} of {len(rows)} rows still "
            f"contain placeholder text instead of prompts. SPEED-Bench ships "
            f"without prompt text for rows whose source datasets do not permit "
            f"redistribution, and the prepare step reports success even when a "
            f"source is unreachable. GuideLLM will not benchmark placeholder "
            f"text. One source, {_GATED_SOURCE}, is gated: accept its terms at "
            f"{HLE_ACCESS_URL} (approval is automatic, and granted per user, not "
            f"per organization), then supply a token via "
            f"'--data kind=speed_bench,...,hf_token=hf_...' (or "
            f"'hf_token_file=/path', the {HF_TOKEN_ENV_VAR} env var, or "
            f"'huggingface-cli login') and retry."
        )

    @staticmethod
    def _has_placeholder(row: dict[str, Any]) -> bool:
        return any(
            str(message.get("content", "")).startswith(TURNS_PLACEHOLDER)
            for message in row.get("messages", [])
        )

    @classmethod
    def _resolution_failed_message(cls, config: str, error: Exception) -> str:
        text = str(error)
        if _GATED_SOURCE in text or "gated" in text.lower():
            return (
                f"SPEED-Bench '{config}' needs '{_GATED_SOURCE}', which is gated "
                f"on HuggingFace. Accept the terms at {HLE_ACCESS_URL} (approval "
                f"is automatic, granted per user), then supply a token via "
                f"hf_token=/hf_token_file=, the {HF_TOKEN_ENV_VAR} env var, or "
                f"'huggingface-cli login', and retry. Underlying error: {error}"
            )
        return (
            f"Failed to resolve SPEED-Bench '{config}' from its source datasets: "
            f"{error}"
        )

    # -- io -----------------------------------------------------------------

    @staticmethod
    def _read_rows(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            raise DataNotSupportedError(f"SPEED-Bench file not found: {path}.")
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
