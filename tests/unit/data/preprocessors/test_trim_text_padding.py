from copy import deepcopy

import pytest
from datasets import Dataset

from guidellm.data.finalizers import GenerativeRequestFinalizer
from guidellm.data.preprocessors import GenerativeColumnMapper, TrimTextPadding
from guidellm.schemas.data import (
    GenerativeColumnMapperArgs,
    GenerativeRequestFinalizerArgs,
    TrimTextPaddingArgs,
)


def text_turn(text, count):
    return {"text_column": [text], "output_tokens_count_column": [count]}


@pytest.fixture
def trim():
    return TrimTextPadding(TrimTextPaddingArgs())


@pytest.mark.regression
@pytest.mark.parametrize("length", [1, 14, 399, 400])
@pytest.mark.parametrize("padding", [("", 0), (None, None)])
def test_indexed_400_slot_pipeline(trim, length, padding):
    """Preserve every real turn and full-history edge. ## WRITTEN BY AI ##"""
    row = {}
    for index in range(400):
        row[f"prompt_{index}"] = f"prompt {index}" if index < length else padding[0]
        row[f"output_tokens_count_{index}"] = 64000 if index < length else padding[1]
    source = Dataset.from_list([row])
    mapper = GenerativeColumnMapper(GenerativeColumnMapperArgs())
    mapper.setup_data([source])
    mapped = mapper([{"dataset": source[0]}])
    original = deepcopy(mapped)
    finalizer = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())
    assert len(finalizer(mapped).nodes) == 400
    graph = finalizer(trim(mapped))
    assert len(graph.nodes) == length
    assert len(graph.edges) == length - 1
    assert mapped == original
    for index in range(length):
        node = graph.nodes[f"turn_{index}"]
        assert node.request.columns["text_column"] == [f"prompt {index}"]
        assert node.request.output_metrics.text_tokens == 64000
    for index, edge in enumerate(graph.edges):
        assert edge.source_node_id == f"turn_{index}"
        assert edge.target_node_id == f"turn_{index + 1}"
        assert edge.history_context == "full"


@pytest.mark.regression
@pytest.mark.parametrize("text", [None, ""])
@pytest.mark.parametrize("count", [None, 0])
def test_null_and_zero_padding(trim, text, count):
    """Accept only the declared padding contract. ## WRITTEN BY AI ##"""
    first = text_turn("hello", 1)
    assert trim([first, text_turn(text, count)]) == [first]


@pytest.mark.regression
@pytest.mark.parametrize(
    "item",
    [
        text_turn("", 1),
        text_turn("hello", 0),
        text_turn(" ", 0),
        {"text_column": [""]},
        {**text_turn("", 0), "prefix_column": ["system"]},
        {**text_turn("", 0), "image_column": [{"image": "x"}]},
        {**text_turn("", 0), "tools_column": [{"type": "function"}]},
        {**text_turn("", 0), "raw_messages_column": [[{"role": "user"}]]},
        {**text_turn("", 0), "relative_timestamp_column": [1.0]},
        {"text_column": ["", ""], "output_tokens_count_column": [0]},
        {"text_column": [""], "output_tokens_count_column": [0, 0]},
        text_turn("", False),
        text_turn("", 0.0),
        text_turn("", "0"),
        {"text_column": "", "output_tokens_count_column": [0]},
        {"text_column": [""], "output_tokens_count_column": 0},
        {"text_column": [], "output_tokens_count_column": []},
    ],
)
def test_other_column_shapes_are_not_trimmed(trim, item):
    """Keep ambiguous or semantically meaningful turns. ## WRITTEN BY AI ##"""
    first = text_turn("hello", 1)
    assert trim([first, item, text_turn("", 0)]) == [first, item]


@pytest.mark.regression
@pytest.mark.parametrize(
    ("items", "message"),
    [
        ([text_turn("", 0)], "All-padding"),
        ([text_turn(None, None), text_turn("", 0)], "All-padding"),
        ([text_turn("", 0), text_turn("a", 1)], "before"),
        ([text_turn("a", 1), text_turn("", 0), text_turn("b", 1)], "before"),
    ],
)
def test_bad_padding_layout_rejected(trim, items, message):
    """Avoid silently changing malformed conversation order. ## WRITTEN BY AI ##"""
    finalizer = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())
    assert len(finalizer(items).nodes) == len(items)
    with pytest.raises(ValueError, match=message):
        trim(items)


@pytest.mark.regression
def test_explicit_graph_is_unchanged(trim):
    """An explicit graph may contain meaningful empty turns. ## WRITTEN BY AI ##"""
    payload = {
        "graph_id": "explicit",
        "turns": [{"node_id": "empty", "columns": text_turn("", 0)}],
    }
    items = [{"conversation_turns_column": [payload]}, text_turn("", 0)]
    original = deepcopy(items)
    assert trim(items) == original
