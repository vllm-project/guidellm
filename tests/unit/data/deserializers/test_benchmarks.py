"""Tests for the named benchmark HuggingFace deserializer (no network)."""

from __future__ import annotations

import pytest
from datasets import Dataset

from guidellm.data.deserializers import benchmarks as benchmarks_module
from guidellm.data.deserializers.benchmarks import BenchmarkDatasetDeserializer
from guidellm.data.schemas import DataNotSupportedError
from guidellm.data.schemas.conversation_graph_data import ConversationGraphData
from guidellm.schemas.data.deserializers.benchmarks import BenchmarkDataArgs


@pytest.fixture
def deserializer():
    return BenchmarkDatasetDeserializer()


def _patch_load(monkeypatch, dataset: Dataset):
    captured: dict[str, object] = {}

    def fake_load_dataset(source, *, split, **kwargs):
        captured["source"] = source
        captured["split"] = split
        captured.update(kwargs)
        return dataset

    monkeypatch.setattr(benchmarks_module, "load_dataset", fake_load_dataset)
    return captured


@pytest.mark.smoke
def test_single_turn_benchmark_normalizes_to_prompt_column(monkeypatch, deserializer):
    """GSM8K's ``question`` column becomes a single ``prompt`` column.

    ## WRITTEN BY AI ##
    """
    captured = _patch_load(
        monkeypatch,
        Dataset.from_dict({"question": ["2+2?", "3+3?"], "answer": ["4", "6"]}),
    )
    result = deserializer(BenchmarkDataArgs(kind="gsm8k"), None, random_seed=0)

    assert captured["source"] == "openai/gsm8k"
    assert captured["split"] == "test"
    assert captured["name"] == "main"
    assert result.column_names == ["prompt"]
    assert result["prompt"] == ["2+2?", "3+3?"]


@pytest.mark.smoke
def test_math500_uses_problem_column(monkeypatch, deserializer):
    """MATH-500's non-default ``problem`` column is picked up by the preset.

    ## WRITTEN BY AI ##
    """
    _patch_load(monkeypatch, Dataset.from_dict({"problem": ["p1", "p2"]}))
    result = deserializer(BenchmarkDataArgs(kind="math500"), None, random_seed=0)
    assert result["prompt"] == ["p1", "p2"]


@pytest.mark.sanity
def test_samples_caps_rows(monkeypatch, deserializer):
    """``samples`` limits the number of normalized rows.

    ## WRITTEN BY AI ##
    """
    _patch_load(monkeypatch, Dataset.from_dict({"text": ["a", "b", "c", "d"]}))
    result = deserializer(
        BenchmarkDataArgs(kind="mbpp", samples=2), None, random_seed=0
    )
    assert result["prompt"] == ["a", "b"]


class _CountingStream:
    """Minimal lazy stand-in for a streaming ``IterableDataset``.

    Mimics what the deserializer uses -- ``column_names`` and iteration -- while
    counting how many rows are actually pulled. Because a real streaming dataset
    only downloads rows as they are iterated, the pulled count equals the number
    of rows that would be downloaded; a count below the total proves the whole
    split is not fetched.
    """

    def __init__(self, rows, counter):
        self._rows = rows
        self._counter = counter
        self.column_names = list(rows[0].keys()) if rows else None

    def __iter__(self):
        for row in self._rows:
            self._counter["pulled"] += 1
            yield row


def _patch_streaming_load(monkeypatch, rows):
    counter = {"pulled": 0}

    def fake_load_dataset(source, *, split, **kwargs):
        # The deserializer must request streaming for a capped download to work.
        assert kwargs.get("streaming") is True
        return _CountingStream(rows, counter)

    monkeypatch.setattr(benchmarks_module, "load_dataset", fake_load_dataset)
    return counter


@pytest.mark.sanity
def test_streaming_downloads_only_requested_samples(monkeypatch, deserializer):
    """Only ``samples`` rows are pulled from a lazy split, not the whole thing.

    This is the core guarantee: with 1000 rows available and samples=5, the
    deserializer pulls exactly 5 -- so a real streaming source downloads 5, not
    1000.

    ## WRITTEN BY AI ##
    """
    rows = [{"problem": f"p{i}"} for i in range(1000)]
    counter = _patch_streaming_load(monkeypatch, rows)

    result = deserializer(
        BenchmarkDataArgs(kind="math500", samples=5), None, random_seed=0
    )

    assert len(result) == 5
    assert counter["pulled"] == 5
    assert counter["pulled"] < len(rows)


@pytest.mark.sanity
def test_multi_turn_downloads_samples_not_turns(monkeypatch, deserializer):
    """For a multi-turn dataset, ``samples`` counts conversations, not turns.

    Each downloaded row is one multi-turn conversation that expands into several
    per-turn requests, so the number of rows downloaded (samples) is distinct
    from the number of turns (requests) produced.

    ## WRITTEN BY AI ##
    """
    # 100 four-turn conversations available; the user asks for 3.
    rows = [{"prompt": [f"t{i}a", f"t{i}b", f"t{i}c", f"t{i}d"]} for i in range(100)]
    counter = _patch_streaming_load(monkeypatch, rows)

    result = deserializer(
        BenchmarkDataArgs(kind="mt_bench", samples=3), None, random_seed=0
    )

    # Exactly 3 conversations (rows) are downloaded...
    assert counter["pulled"] == 3
    assert len(result) == 3
    # ...but they carry 12 turns in total, so samples != turns.
    graphs = [
        ConversationGraphData.model_validate_json(row)
        for row in result["conversation_turns"]
    ]
    total_turns = sum(len(graph.turns) for graph in graphs)
    assert total_turns == 12
    assert counter["pulled"] != total_turns


@pytest.mark.sanity
def test_samples_requests_streaming_download(monkeypatch, deserializer):
    """A positive ``samples`` loads the split in streaming mode.

    Streaming is what turns the build loop's early stop into a bounded
    download instead of pulling the whole split and discarding the remainder.

    ## WRITTEN BY AI ##
    """
    captured = _patch_load(monkeypatch, Dataset.from_dict({"problem": ["p1", "p2"]}))
    deserializer(
        BenchmarkDataArgs(kind="math500", samples=1), None, random_seed=0
    )
    assert captured["streaming"] is True


@pytest.mark.sanity
def test_unbounded_samples_does_not_stream(monkeypatch, deserializer):
    """The default (``samples=-1``) keeps the original eager, full-split load.

    ## WRITTEN BY AI ##
    """
    captured = _patch_load(monkeypatch, Dataset.from_dict({"problem": ["p1", "p2"]}))
    deserializer(BenchmarkDataArgs(kind="math500"), None, random_seed=0)
    assert "streaming" not in captured


@pytest.mark.smoke
def test_mt_bench_multi_turn_emits_conversation_graph(monkeypatch, deserializer):
    """MT-Bench rows become multi-turn conversation_turns graphs.

    ## WRITTEN BY AI ##
    """
    _patch_load(
        monkeypatch,
        Dataset.from_dict({"prompt": [["turn one", "turn two"], ["solo"]]}),
    )
    result = deserializer(BenchmarkDataArgs(kind="mt_bench"), None, random_seed=0)

    assert result.column_names == ["conversation_turns"]
    first = ConversationGraphData.model_validate_json(result["conversation_turns"][0])
    texts = [t.columns["text_column"][0] for t in first.turns]
    assert texts == ["turn one", "turn two"]
    # Turn 1 depends on turn 0 (sequential history).
    assert first.turns[1].parents[0].parent_node_id == first.turns[0].node_id


@pytest.mark.sanity
def test_mt_bench_single_turn_override(monkeypatch, deserializer):
    """multi_turn=False collapses MT-Bench rows to the first user turn.

    ## WRITTEN BY AI ##
    """
    _patch_load(
        monkeypatch,
        Dataset.from_dict({"prompt": [["turn one", "turn two"]]}),
    )
    result = deserializer(
        BenchmarkDataArgs(kind="mt_bench", multi_turn=False), None, random_seed=0
    )
    assert result.column_names == ["prompt"]
    assert result["prompt"] == ["turn one"]


@pytest.mark.sanity
def test_missing_prompt_column_raises(monkeypatch, deserializer):
    """A dataset missing the preset's text column raises a clear error.

    ## WRITTEN BY AI ##
    """
    _patch_load(monkeypatch, Dataset.from_dict({"unexpected": ["x"]}))
    with pytest.raises(DataNotSupportedError):
        deserializer(BenchmarkDataArgs(kind="gsm8k"), None, random_seed=0)


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("kind", "prompt_column", "make_rows"),
    [
        ("gsm8k", "question", lambda prompts: prompts),
        ("math500", "problem", lambda prompts: prompts),
        ("humaneval", "prompt", lambda prompts: prompts),
        ("mbpp", "text", lambda prompts: prompts),
        # MT-Bench rows carry a list of turn strings per row, not a flat string;
        # the multi-turn path iterates each row's value, so each row is a
        # single-turn list to avoid character-by-character iteration.
        ("mt_bench", "prompt", lambda prompts: [[p] for p in prompts]),
    ],
)
@pytest.mark.parametrize("samples", [1, 10, 50, 100])
def test_benchmark_sample_limits(
    monkeypatch, deserializer, kind, prompt_column, make_rows, samples
):
    """Verify sample limits across named benchmark datasets.

    ## WRITTEN BY AI ##
    """
    prompts = [f"Prompt {i}" for i in range(150)]

    _patch_load(
        monkeypatch,
        Dataset.from_dict({prompt_column: make_rows(prompts)}),
    )

    result = deserializer(
        BenchmarkDataArgs(
            kind=kind,
            samples=samples,
            multi_turn=False,
        ),
        None,
        random_seed=0,
    )

    assert len(result) == samples
    assert result.column_names == ["prompt"]
    assert result["prompt"] == prompts[:samples]
