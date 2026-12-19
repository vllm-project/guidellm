"""Tests for the SPEED-Bench deserializer's local-file path (no network)."""

from __future__ import annotations

import json
import os

import httpx2
import httpx2_respx
import pytest
from datasets import Dataset

from guidellm.data.deserializers import speed_bench as speed_bench_module
from guidellm.data.deserializers.speed_bench import (
    HF_AUTH_CHECK_URL,
    TURNS_PLACEHOLDER,
    SpeedBenchDatasetDeserializer,
)
from guidellm.data.schemas import DataNotSupportedError
from guidellm.data.schemas.conversation_graph_data import ConversationGraphData
from guidellm.schemas.data.deserializers.speed_bench import (
    SPEED_BENCH_CATEGORIES,
    SPEED_BENCH_CONFIGS,
    SpeedBenchDataArgs,
    categories_for_config,
)


@pytest.fixture
def deserializer():
    return SpeedBenchDatasetDeserializer()


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def _msg_row(question_id, category, contents):
    return {
        "question_id": question_id,
        "category": category,
        "messages": [{"role": "user", "content": c} for c in contents],
    }


@pytest.mark.smoke
def test_local_file_multi_turn_builds_conversation_graph(deserializer, tmp_path):
    """A pre-resolved JSONL becomes multi-turn conversation_turns graphs.

    ## WRITTEN BY AI ##
    """
    path = _write_jsonl(
        tmp_path / "qualitative.jsonl",
        [_msg_row("q1", "coding", ["write a func", "add a test"])],
    )
    result = deserializer(SpeedBenchDataArgs(source=str(path)), None, random_seed=0)
    assert result.column_names == ["conversation_turns"]
    graph = ConversationGraphData.model_validate_json(result["conversation_turns"][0])
    assert [t.columns["text_column"][0] for t in graph.turns] == [
        "write a func",
        "add a test",
    ]


@pytest.mark.sanity
def test_local_file_single_turn_takes_first_message(deserializer, tmp_path):
    """multi_turn=False uses only the first user message as a flat prompt.

    ## WRITTEN BY AI ##
    """
    path = _write_jsonl(
        tmp_path / "qualitative.jsonl",
        [_msg_row("q1", "math", ["first", "second"])],
    )
    result = deserializer(
        SpeedBenchDataArgs(source=str(path), multi_turn=False), None, random_seed=0
    )
    assert result.column_names == ["prompt"]
    assert result["prompt"] == ["first"]


@pytest.mark.sanity
def test_category_filter(deserializer, tmp_path):
    """Only rows matching the requested category are kept.

    ## WRITTEN BY AI ##
    """
    path = _write_jsonl(
        tmp_path / "qualitative.jsonl",
        [
            _msg_row("q1", "coding", ["c-prompt"]),
            _msg_row("q2", "math", ["m-prompt"]),
        ],
    )
    result = deserializer(
        SpeedBenchDataArgs(source=str(path), category="math", multi_turn=False),
        None,
        random_seed=0,
    )
    assert result["prompt"] == ["m-prompt"]


@pytest.mark.sanity
def test_category_filter_no_match_raises(deserializer, tmp_path):
    """A category matching no rows raises a clear error.

    ## WRITTEN BY AI ##
    """
    path = _write_jsonl(
        tmp_path / "qualitative.jsonl", [_msg_row("q1", "coding", ["x"])]
    )
    with pytest.raises(DataNotSupportedError, match="matched none"):
        deserializer(
            SpeedBenchDataArgs(source=str(path), category="nope"),
            None,
            random_seed=0,
        )


@pytest.mark.smoke
def test_placeholder_rows_are_rejected(deserializer, tmp_path):
    """Unresolved placeholder prompts are refused rather than benchmarked.

    ## WRITTEN BY AI ##
    """
    path = _write_jsonl(
        tmp_path / "qualitative.jsonl",
        [_msg_row("q1", "coding", [f"{TURNS_PLACEHOLDER} (hle row)"])],
    )
    with pytest.raises(DataNotSupportedError, match="placeholder"):
        deserializer(SpeedBenchDataArgs(source=str(path)), None, random_seed=0)


@pytest.mark.sanity
@pytest.mark.parametrize("bad", ["../escape", "a/b", "not a config"])
def test_invalid_config_name_rejected(deserializer, bad):
    """A config name that is not a bare token is rejected before any IO.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(DataNotSupportedError):
        SpeedBenchDatasetDeserializer._validate_config_name(bad)


@pytest.mark.sanity
def test_unknown_config_name_rejected(deserializer):
    """A syntactically valid but unknown config is rejected with valid options.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(DataNotSupportedError, match="Valid configs"):
        SpeedBenchDatasetDeserializer._validate_config_name("throughput_4k")


@pytest.mark.sanity
def test_category_enumeration_covers_every_config():
    """Every published config exposes a non-empty category list.

    ## WRITTEN BY AI ##
    """
    assert set(SPEED_BENCH_CATEGORIES) == set(SPEED_BENCH_CONFIGS)
    assert all(SPEED_BENCH_CATEGORIES[c] for c in SPEED_BENCH_CONFIGS)
    assert "coding" in categories_for_config("qualitative")
    assert categories_for_config("throughput_1k") == (
        "low_entropy",
        "mixed",
        "high_entropy",
    )
    assert categories_for_config("unknown_config") == ()


@pytest.mark.smoke
def test_unknown_category_rejected_before_resolve():
    """A category not in the split is rejected early, listing valid categories.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(DataNotSupportedError, match="Valid categories"):
        SpeedBenchDatasetDeserializer._validate_category("qualitative", "nope")


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("config", "category"),
    [("qualitative", "coding"), ("throughput_1k", "mixed")],
)
def test_valid_category_passes_early_validation(config, category):
    """A category that exists in the split passes early validation (no raise).

    ## WRITTEN BY AI ##
    """
    SpeedBenchDatasetDeserializer._validate_category(config, category)


@pytest.mark.sanity
def test_no_category_skips_validation():
    """Omitting the category is always valid (full-split run).

    ## WRITTEN BY AI ##
    """
    SpeedBenchDatasetDeserializer._validate_category("qualitative", None)


# -- Hugging Face credential handling ---------------------------------------


@pytest.mark.smoke
def test_hf_token_inline_resolves_and_strips():
    """An inline hf_token is resolved with surrounding whitespace stripped.

    ## WRITTEN BY AI ##
    """
    args = SpeedBenchDataArgs(hf_token="  hf_abc  \n")
    assert args.resolve_hf_token() == "hf_abc"


@pytest.mark.smoke
def test_hf_token_is_masked_in_repr_and_dump():
    """The raw token never appears in repr/str or a model dump.

    ## WRITTEN BY AI ##
    """
    args = SpeedBenchDataArgs(hf_token="hf_secret_value")
    assert "hf_secret_value" not in repr(args)
    assert "hf_secret_value" not in str(args)
    assert "hf_secret_value" not in str(args.model_dump())


@pytest.mark.sanity
def test_hf_token_and_file_are_mutually_exclusive(tmp_path):
    """Supplying both hf_token and hf_token_file is rejected.

    ## WRITTEN BY AI ##
    """
    token_file = tmp_path / "tok"
    token_file.write_text("hf_fromfile", encoding="utf-8")
    with pytest.raises(ValueError, match="only one of 'hf_token' or 'hf_token_file'"):
        SpeedBenchDataArgs(hf_token="hf_inline", hf_token_file=str(token_file))


@pytest.mark.sanity
def test_hf_token_file_is_read_and_stripped(tmp_path):
    """hf_token_file contents are read and whitespace-stripped.

    ## WRITTEN BY AI ##
    """
    token_file = tmp_path / "tok"
    token_file.write_text("  hf_fromfile\n", encoding="utf-8")
    args = SpeedBenchDataArgs(hf_token_file=str(token_file))
    assert args.resolve_hf_token() == "hf_fromfile"


@pytest.mark.sanity
def test_hf_token_file_missing_raises(tmp_path):
    """A non-existent hf_token_file raises a clear error on resolution.

    ## WRITTEN BY AI ##
    """
    args = SpeedBenchDataArgs(hf_token_file=str(tmp_path / "does-not-exist"))
    with pytest.raises(ValueError, match="Could not read SPEED-Bench 'hf_token_file'"):
        args.resolve_hf_token()


@pytest.mark.sanity
def test_hf_token_file_empty_raises(tmp_path):
    """An empty (whitespace-only) hf_token_file raises a clear error.

    ## WRITTEN BY AI ##
    """
    token_file = tmp_path / "tok"
    token_file.write_text("   \n", encoding="utf-8")
    args = SpeedBenchDataArgs(hf_token_file=str(token_file))
    with pytest.raises(ValueError, match="is empty after stripping"):
        args.resolve_hf_token()


@pytest.mark.sanity
def test_hf_token_falls_back_to_env(monkeypatch):
    """With no inline token or file, HF_TOKEN env var is used (stripped).

    ## WRITTEN BY AI ##
    """
    monkeypatch.setenv("HF_TOKEN", "  hf_fromenv\n")
    args = SpeedBenchDataArgs()
    assert args.resolve_hf_token() == "hf_fromenv"


@pytest.mark.sanity
def test_hf_token_inline_takes_precedence_over_env(monkeypatch):
    """An inline token wins over the HF_TOKEN env var.

    ## WRITTEN BY AI ##
    """
    monkeypatch.setenv("HF_TOKEN", "hf_fromenv")
    args = SpeedBenchDataArgs(hf_token="hf_inline")
    assert args.resolve_hf_token() == "hf_inline"


@pytest.mark.sanity
def test_hf_token_none_when_unset(monkeypatch):
    """Resolution returns None when no source provides a token.

    ## WRITTEN BY AI ##
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert SpeedBenchDataArgs().resolve_hf_token() is None


# -- HF_TOKEN environment scoping -------------------------------------------


@pytest.mark.sanity
def test_hf_token_env_sets_and_restores(monkeypatch):
    """The context manager exports then restores a prior HF_TOKEN value.

    ## WRITTEN BY AI ##
    """
    monkeypatch.setenv("HF_TOKEN", "prior")
    with SpeedBenchDatasetDeserializer._hf_token_env("scoped"):
        assert os.environ["HF_TOKEN"] == "scoped"
    assert os.environ["HF_TOKEN"] == "prior"


@pytest.mark.sanity
def test_hf_token_env_unsets_when_absent(monkeypatch):
    """When HF_TOKEN was unset, the context manager removes it again.

    ## WRITTEN BY AI ##
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with SpeedBenchDatasetDeserializer._hf_token_env("scoped"):
        assert os.environ["HF_TOKEN"] == "scoped"
    assert "HF_TOKEN" not in os.environ


@pytest.mark.sanity
def test_hf_token_env_noop_without_token(monkeypatch):
    """A None token leaves the environment untouched.

    ## WRITTEN BY AI ##
    """
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with SpeedBenchDatasetDeserializer._hf_token_env(None):
        assert "HF_TOKEN" not in os.environ


# -- Preflight gated-source access check -------------------------------------


@pytest.mark.smoke
def test_preflight_passes_on_200(respx_mock: httpx2_respx.Router):
    """A 200 from the auth-check endpoint allows resolution to proceed.

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(status_code=200)
    SpeedBenchDatasetDeserializer._preflight_hf_access("hf_ok")


@pytest.mark.smoke
def test_preflight_sends_bearer_token(respx_mock: httpx2_respx.Router):
    """The resolved token is sent as a Bearer Authorization header.

    ## WRITTEN BY AI ##
    """
    route = respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(
        status_code=200
    )
    SpeedBenchDatasetDeserializer._preflight_hf_access("hf_tok123")
    assert route.called
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer hf_tok123"


@pytest.mark.sanity
def test_preflight_omits_auth_header_without_token(respx_mock: httpx2_respx.Router):
    """With no token, no Authorization header is sent.

    ## WRITTEN BY AI ##
    """
    route = respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(
        status_code=200
    )
    SpeedBenchDatasetDeserializer._preflight_hf_access(None)
    assert "Authorization" not in route.calls.last.request.headers


@pytest.mark.sanity
def test_preflight_401_without_token_asks_for_one(respx_mock: httpx2_respx.Router):
    """A 401 with no token yields a 'no token found' message.

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(status_code=401)
    with pytest.raises(DataNotSupportedError, match="No Hugging Face token found"):
        SpeedBenchDatasetDeserializer._preflight_hf_access(None)


@pytest.mark.sanity
def test_preflight_401_with_token_reports_invalid(respx_mock: httpx2_respx.Router):
    """A 401 with a token reports it as invalid/expired, token-free.

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(status_code=401)
    with pytest.raises(DataNotSupportedError) as excinfo:
        SpeedBenchDatasetDeserializer._preflight_hf_access("hf_bad")
    assert "invalid or expired" in str(excinfo.value)
    assert "hf_bad" not in str(excinfo.value)


@pytest.mark.sanity
def test_preflight_403_reports_terms_not_accepted(respx_mock: httpx2_respx.Router):
    """A 403 reports authorization failure (terms not accepted).

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(status_code=403)
    with pytest.raises(DataNotSupportedError, match="not authorized"):
        SpeedBenchDatasetDeserializer._preflight_hf_access("hf_ok")


@pytest.mark.sanity
def test_preflight_transient_5xx_proceeds(respx_mock: httpx2_respx.Router):
    """A 5xx is transient: the preflight logs and proceeds (no raise).

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").respond(status_code=503)
    SpeedBenchDatasetDeserializer._preflight_hf_access("hf_ok")


@pytest.mark.sanity
def test_preflight_network_error_proceeds(respx_mock: httpx2_respx.Router):
    """A transport error is non-fatal: the preflight proceeds (no raise).

    ## WRITTEN BY AI ##
    """
    respx_mock.route(url=HF_AUTH_CHECK_URL, method="GET").mock(
        side_effect=httpx2.ConnectError("boom")
    )
    SpeedBenchDatasetDeserializer._preflight_hf_access("hf_ok")


# -- download limiting (sample cap) ----------------------------------------


@pytest.mark.sanity
def test_cache_path_full_config_is_shared():
    """An uncapped request caches under the bare config name (shared cache).

    The per-category sweep relies on this shared cache so the sources are
    resolved only once; a category alone must not change the path.

    ## WRITTEN BY AI ##
    """
    full = SpeedBenchDatasetDeserializer.cache_path_for("qualitative")
    with_cat = SpeedBenchDatasetDeserializer.cache_path_for(
        "qualitative", category="math"
    )
    assert full.name == "qualitative.jsonl"
    assert with_cat.name == "qualitative.jsonl"


@pytest.mark.sanity
def test_cache_path_capped_request_is_distinct():
    """A capped request caches under a distinct, self-describing name.

    This guarantees a truncated slice is never served as, or overwritten
    onto, the complete config.

    ## WRITTEN BY AI ##
    """
    capped = SpeedBenchDatasetDeserializer.cache_path_for("qualitative", samples=10)
    capped_cat = SpeedBenchDatasetDeserializer.cache_path_for(
        "qualitative", category="math", samples=10
    )
    full = SpeedBenchDatasetDeserializer.cache_path_for("qualitative")
    assert capped.name == "qualitative__n10.jsonl"
    assert capped_cat.name == "qualitative__cat-math__n10.jsonl"
    assert len({capped, capped_cat, full}) == 3


@pytest.mark.sanity
def test_limit_manifest_unbounded_returns_dataset_unchanged():
    """``samples <= 0`` resolves the whole manifest unchanged.

    ## WRITTEN BY AI ##
    """
    dataset = Dataset.from_dict({"category": ["a", "b"], "turns": [["x"], ["y"]]})
    result = SpeedBenchDatasetDeserializer._limit_manifest(
        dataset, category=None, samples=-1
    )
    assert result is dataset


@pytest.mark.sanity
def test_limit_manifest_truncates_to_samples():
    """A positive ``samples`` slices the manifest before resolution.

    ## WRITTEN BY AI ##
    """
    dataset = Dataset.from_dict({"category": list("abcde"), "turns": [["x"]] * 5})
    result = SpeedBenchDatasetDeserializer._limit_manifest(
        dataset, category=None, samples=2
    )
    assert len(result) == 2
    assert result["category"] == ["a", "b"]


@pytest.mark.sanity
def test_limit_manifest_filters_category_before_slicing():
    """With a category set, the slice is drawn from that category's rows.

    ## WRITTEN BY AI ##
    """
    dataset = Dataset.from_dict(
        {
            "category": ["math", "coding", "math", "coding", "math"],
            "turns": [["t0"], ["t1"], ["t2"], ["t3"], ["t4"]],
        }
    )
    result = SpeedBenchDatasetDeserializer._limit_manifest(
        dataset, category="math", samples=2
    )
    assert result["category"] == ["math", "math"]
    assert result["turns"] == [["t0"], ["t2"]]


@pytest.mark.sanity
def test_limit_manifest_caps_at_available_rows():
    """Requesting more samples than exist returns every available row.

    ## WRITTEN BY AI ##
    """
    dataset = Dataset.from_dict({"category": ["a", "b"], "turns": [["x"], ["y"]]})
    result = SpeedBenchDatasetDeserializer._limit_manifest(
        dataset, category=None, samples=100
    )
    assert len(result) == 2


class _RecordingResolver:
    """Fake vendored resolver that records how many rows it is asked to resolve.

    The real resolver downloads each referenced source dataset in full, so the
    number of rows it receives bounds how many sources are fetched. Recording it
    proves the manifest is narrowed *before* the expensive per-source downloads.
    """

    def __init__(self):
        self.rows_seen: int | None = None

    def _resolve_external_data(self, dataset, speed_config):
        _ = speed_config
        self.rows_seen = len(dataset)
        return dataset


def _manifest(categories):
    """Build a fake SPEED-Bench manifest with resolved (non-placeholder) turns."""
    return Dataset.from_dict(
        {
            "turns": [[f"real turn {i}"] for i in range(len(categories))],
            "source": ["https://huggingface.co/datasets/x"] * len(categories),
            "category": list(categories),
        }
    )


def _patch_resolution(monkeypatch, tmp_path, manifest):
    """Point the cache at tmp, stub the manifest load, and record resolver rows."""
    monkeypatch.setenv("GUIDELLM_DATASET_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        speed_bench_module, "hf_load_dataset", lambda *a, **k: manifest
    )
    resolver = _RecordingResolver()
    monkeypatch.setattr(
        SpeedBenchDatasetDeserializer,
        "_import_resolver",
        staticmethod(lambda: resolver),
    )
    return resolver


@pytest.mark.sanity
def test_resolve_limits_sources_to_samples(monkeypatch, tmp_path):
    """Only the first ``samples`` manifest rows reach the resolver.

    With 100 rows in the manifest and samples=10, the resolver -- which drives
    the per-source downloads -- is handed exactly 10 rows, so only those rows'
    sources are downloaded instead of every source the full config touches.

    ## WRITTEN BY AI ##
    """
    manifest = _manifest(["math"] * 100)
    resolver = _patch_resolution(monkeypatch, tmp_path, manifest)

    cache_path = SpeedBenchDatasetDeserializer.resolve_config(
        "qualitative", samples=10, hf_token=None
    )

    assert resolver.rows_seen == 10
    assert cache_path.name == "qualitative__n10.jsonl"
    assert cache_path.exists()
    assert len(SpeedBenchDatasetDeserializer._read_rows(cache_path)) == 10


@pytest.mark.sanity
def test_resolve_limits_category_then_samples(monkeypatch, tmp_path):
    """A category is applied before the slice, so the resolver sees that category.

    ## WRITTEN BY AI ##
    """
    manifest = _manifest(["math", "coding"] * 50)  # 100 rows, 50 math / 50 coding
    resolver = _patch_resolution(monkeypatch, tmp_path, manifest)

    cache_path = SpeedBenchDatasetDeserializer.resolve_config(
        "qualitative", category="math", samples=5, hf_token=None
    )

    assert resolver.rows_seen == 5
    assert cache_path.name == "qualitative__cat-math__n5.jsonl"


@pytest.mark.sanity
def test_resolve_unbounded_resolves_whole_manifest(monkeypatch, tmp_path):
    """Without a cap, the whole manifest is resolved and cached under the config.

    ## WRITTEN BY AI ##
    """
    manifest = _manifest(["math"] * 100)
    resolver = _patch_resolution(monkeypatch, tmp_path, manifest)

    cache_path = SpeedBenchDatasetDeserializer.resolve_config(
        "qualitative", samples=-1, hf_token=None
    )

    assert resolver.rows_seen == 100
    assert cache_path.name == "qualitative.jsonl"


@pytest.mark.sanity
def test_multi_turn_samples_cap_counts_conversations_not_turns(deserializer, tmp_path):
    """For multi-turn SPEED-Bench, ``samples`` caps conversations (rows), not turns.

    Each sampled row is one multi-turn conversation whose turns each become a
    separate request, so samples and turn count are distinct quantities.

    ## WRITTEN BY AI ##
    """
    rows = [_msg_row(i, "math", [f"t{i}a", f"t{i}b", f"t{i}c"]) for i in range(10)]
    path = _write_jsonl(tmp_path / "resolved.jsonl", rows)

    result = deserializer(
        SpeedBenchDataArgs(source=str(path), samples=3, multi_turn=True),
        None,
        random_seed=0,
    )

    # Three conversations kept...
    assert len(result) == 3
    # ...carrying nine turns in total, so samples (3) != turns (9).
    graphs = [
        ConversationGraphData.model_validate_json(row)
        for row in result["conversation_turns"]
    ]
    total_turns = sum(len(graph.turns) for graph in graphs)
    assert total_turns == 9
