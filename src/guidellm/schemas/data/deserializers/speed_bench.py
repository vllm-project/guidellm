from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from guidellm.schemas.data.entrypoints import DataArgs

__all__ = [
    "HF_TOKEN_ENV_VAR",
    "SPEED_BENCH_CATEGORIES",
    "SPEED_BENCH_CONFIGS",
    "SpeedBenchDataArgs",
    "categories_for_config",
]

# Standard Hugging Face token environment variable, used as the fallback when
# neither ``hf_token`` nor ``hf_token_file`` is supplied on the command line.
# This mirrors the variable the Hugging Face CLI and the ``datasets`` library
# already honor, and the one GuideLLM reads elsewhere (see
# ``guidellm.data.builders.push_dataset_to_hub``).
HF_TOKEN_ENV_VAR = "HF_TOKEN"  # noqa: S105 - env var name, not a secret value

# The seven configs the resolver and nvidia/SPEED-Bench publish.
SPEED_BENCH_CONFIGS: tuple[str, ...] = (
    "qualitative",
    "throughput_1k",
    "throughput_2k",
    "throughput_8k",
    "throughput_16k",
    "throughput_32k",
    "throughput_100k",
)

# Categories available within each config, mirroring the splits AIPerf exposes.
# The qualitative split carries semantic-domain categories; every throughput
# split carries the same three entropy tiers. Used to validate ``category=``
# before the (expensive) resolve and to drive the per-category sweep helper
# in ``contrib/speed_bench_per_category.py``.
_QUALITATIVE_CATEGORIES: tuple[str, ...] = (
    "coding",
    "humanities",
    "math",
    "multilingual",
    "qa",
    "rag",
    "reasoning",
    "roleplay",
    "stem",
    "summarization",
    "writing",
)
_THROUGHPUT_CATEGORIES: tuple[str, ...] = (
    "low_entropy",
    "mixed",
    "high_entropy",
)
SPEED_BENCH_CATEGORIES: dict[str, tuple[str, ...]] = {
    "qualitative": _QUALITATIVE_CATEGORIES,
    "throughput_1k": _THROUGHPUT_CATEGORIES,
    "throughput_2k": _THROUGHPUT_CATEGORIES,
    "throughput_8k": _THROUGHPUT_CATEGORIES,
    "throughput_16k": _THROUGHPUT_CATEGORIES,
    "throughput_32k": _THROUGHPUT_CATEGORIES,
    "throughput_100k": _THROUGHPUT_CATEGORIES,
}


def categories_for_config(config: str) -> tuple[str, ...]:
    """Return the known categories for a SPEED-Bench config (empty if unknown)."""
    return SPEED_BENCH_CATEGORIES.get(config, ())


@DataArgs.register(["speed_bench", "speedbench", "speed-bench"])
class SpeedBenchDataArgs(DataArgs):
    """Arguments for the SPEED-Bench prompt-dataset deserializer.

    SPEED-Bench (``nvidia/SPEED-Bench``) publishes placeholder rows for prompts
    whose source datasets do not permit redistribution. This deserializer
    resolves them by running the vendored upstream prepare script against the
    original source datasets, caching the resolved config locally, then serving
    categories as views over it. A pre-resolved JSONL may instead be supplied
    via ``source`` to skip resolution entirely.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    kind: Literal["speed_bench", "speedbench", "speed-bench"] = Field(  # type: ignore[assignment]
        default="speed_bench",
        description="Type identifier for the SPEED-Bench deserializer.",
    )
    source: Any = Field(
        default=None,
        validation_alias=AliasChoices("source", "src", "from", "path", "file"),
        description="Optional path to a pre-resolved SPEED-Bench JSONL file "
        "(rows with a 'messages' array). When set, resolution is skipped and "
        "the file is read directly; placeholder rows are still rejected.",
    )
    config: str = Field(
        default="qualitative",
        validation_alias=AliasChoices("config", "subset", "hf_subset"),
        description="SPEED-Bench config to resolve (e.g. 'qualitative', "
        "'throughput_1k', ... 'throughput_100k').",
    )
    category: str | None = Field(
        default=None,
        description="When set, only rows whose 'category' matches are loaded "
        "(e.g. 'coding', 'math', 'low_entropy'). Enables per-category runs.",
    )
    multi_turn: bool = Field(
        default=True,
        description="When True, all turns in a row are emitted as a multi-turn "
        "conversation; when False, only the first user turn is used.",
    )
    hf_dataset_name: str = Field(
        default="nvidia/SPEED-Bench",
        description="HuggingFace dataset identifier for the SPEED-Bench manifest.",
    )
    hf_split: str = Field(
        default="test",
        description="SPEED-Bench manifest split; the dataset publishes 'test'.",
    )
    revision: str | None = Field(
        default=None,
        description="Override the pinned SPEED-Bench manifest revision. Leave "
        "unset to use the pinned, reproducible default.",
    )
    samples: int = Field(
        default=-1,
        description="Maximum number of rows to read; -1 reads all matching rows.",
    )
    hf_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("hf_token", "token"),
        description="Hugging Face access token used to resolve gated SPEED-Bench "
        "source datasets (e.g. 'cais/hle'). Mutually exclusive with "
        "'hf_token_file'. When neither is set, the HF_TOKEN environment variable "
        "(and any cached 'huggingface-cli login' credential) is used. Prefer a "
        "scoped, read-only token; avoid passing literal secrets on the command "
        "line where shell history may record them.",
        examples=["hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"],
    )
    hf_token_file: str | None = Field(
        default=None,
        validation_alias=AliasChoices("hf_token_file", "token_file"),
        description="Path to a file whose contents are a Hugging Face access "
        "token. Preferred over 'hf_token' for production use (secret files / "
        "secret-manager injection). Mutually exclusive with 'hf_token'.",
        examples=["/secrets/hf-token"],
    )

    @field_validator("hf_token", mode="after")
    @classmethod
    def _strip_hf_token(cls, value: SecretStr | None) -> SecretStr | None:
        """Strip surrounding whitespace from an inline token; drop if empty.

        Tokens pasted from a shell, a file, or a secret manager routinely carry
        a trailing newline or stray spaces. Hugging Face rejects a token with
        whitespace, so normalize here. An all-whitespace value becomes ``None``
        so the normal fallback chain (file, then ``HF_TOKEN``) still applies.
        """
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        return SecretStr(stripped) if stripped else None

    @field_validator("hf_token_file", mode="after")
    @classmethod
    def _strip_hf_token_file(cls, value: str | None) -> str | None:
        """Strip whitespace from the token-file path; drop if empty."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def _validate_token_mutual_exclusion(self) -> SpeedBenchDataArgs:
        """Reject supplying both an inline token and a token file.

        Mirrors the recommended ``api_key`` / ``api_key_file`` contract: the two
        credential sources are mutually exclusive so there is never ambiguity
        about which one is authoritative.
        """
        if self.hf_token is not None and self.hf_token_file is not None:
            raise ValueError(
                "Provide only one of 'hf_token' or 'hf_token_file' for "
                "SPEED-Bench, not both. 'hf_token' passes the token inline; "
                "'hf_token_file' reads it from a file."
            )
        return self

    def resolve_hf_token(self) -> str | None:
        """Resolve the Hugging Face token from the configured sources.

        Resolution order, first match wins:

        1. ``hf_token`` (inline, from the command line or env config).
        2. ``hf_token_file`` (contents of the referenced file).
        3. The ``HF_TOKEN`` environment variable.

        The returned value is whitespace-stripped. Returns ``None`` when no
        token is configured in any source, leaving any cached
        ``huggingface-cli login`` credential to be used by the loader. The raw
        token is never logged or serialized.

        :return: The resolved token, or ``None`` if none is configured.
        :raises ValueError: If ``hf_token_file`` is set but cannot be read, or
            its contents are empty.
        """
        if self.hf_token is not None:
            return self.hf_token.get_secret_value()

        if self.hf_token_file is not None:
            path = Path(self.hf_token_file)
            try:
                contents = path.read_text(encoding="utf-8")
            except OSError as err:
                raise ValueError(
                    f"Could not read SPEED-Bench 'hf_token_file' at {path}: "
                    f"{err.strerror or err}."
                ) from err
            token = contents.strip()
            if not token:
                raise ValueError(
                    f"SPEED-Bench 'hf_token_file' at {path} is empty after "
                    f"stripping whitespace; it must contain a token."
                )
            return token

        env_token = os.environ.get(HF_TOKEN_ENV_VAR)
        if env_token:
            stripped = env_token.strip()
            if stripped:
                return stripped

        return None
