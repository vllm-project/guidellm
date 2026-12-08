import dataclasses
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from logot import Logot
from logot.logged import debug, warning
from pydantic import ValidationError

from guidellm.data.deserializers import DatasetDeserializerFactory
from guidellm.data.deserializers.trace_common import TraceDatasetDeserializer
from guidellm.data.schemas import DataNotSupportedError, InvalidRowError
from guidellm.data.schemas.conversation_graph_data import (
    ConversationGraphData,
    ConversationTurnData,
)
from guidellm.schemas.data import DEFAULT_SYNTHETIC_TOOLS, WEKATraceFormatArgs
from guidellm.settings import settings
from tests.unit.data.deserializers.trace_test_utils import trace_file_source


def ascending_processor() -> Mock:
    """Tokenizer where each whitespace-delimited word is assigned a token
    in ascending order starting from 0. This is incompatible with most WEKA
    traces as there is no way to generate distinct token blocks for sibling
    nodes."""
    proc = Mock()
    proc.encode.side_effect = lambda text, **_kwargs: list(range(len(text.split())))
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: " ".join(
        f"tok{i}" for i, _ in enumerate(tokens)
    )
    return proc


def compatible_processor() -> Mock:
    """Tokenizer where each whitespace-delimited word is assigned a token
    selected from a range of random integers. This is compatible with most
    WEKA traces as there is a way to generate distinct token blocks for
    sibling nodes."""
    random.seed(0)
    proc = Mock()
    proc.encode.side_effect = lambda text, **_kwargs: [
        random.randint(0, 1000) for _ in range(len(text.split()))
    ]
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: " ".join(
        f"tok{t}" for t in tokens
    )
    return proc


def write_trace(tmp_path: Path, content: str, suffix: str = ".jsonl") -> Path:
    path = tmp_path / f"trace{suffix}"
    path.write_text(content)
    return path


def make_valid_hash_ids(prompt_lengths: list[int], block_size: int) -> list[list[int]]:
    """Hash IDs in WEKA format start at 1, and only create IDs for full token
    blocks."""
    hash_ids = []
    for length in prompt_lengths:
        n_ids = math.floor(length / block_size)
        hash_ids.append(list(range(1, n_ids + 1)))
    return hash_ids


@dataclasses.dataclass
class TraceColumnGenerator:
    name: str
    # Function with row index as the one argument
    data_generator: Callable[[int], Any]


def generate_trace(num_rows: int, columns: list[TraceColumnGenerator]) -> str:
    """Returns valid JSON lines."""
    return "\n".join(
        "{"
        + ", ".join(
            f'"{col.name}": {col.data_generator(idx)}' for col in columns
        ).replace("'", '"')
        + "}"
        for idx in range(num_rows)
    )


def generate_weka_trace(
    num_rows: int,
    num_virtual_rows: int,
    non_wrapper_cols: list[TraceColumnGenerator],
    virtual_cols: list[TraceColumnGenerator],
) -> str:
    trace_rows = generate_trace(num_virtual_rows, virtual_cols)
    json_data = [json.loads(s) for s in trace_rows.split("\n")]
    cols = non_wrapper_cols + [TraceColumnGenerator("requests", lambda _: json_data)]
    return generate_trace(num_rows, cols)


def load_graph_turns(row: dict) -> list[ConversationTurnData]:
    graph = ConversationGraphData.model_validate(json.loads(row["conversation_turns"]))
    return graph.turns


def get_from_kwargs(keys, kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if k in keys}


def all_equal(items: list):
    return len(set(items)) == 1


def all_distinct(items: list):
    seen = set()
    return not any(i in seen or seen.add(i) for i in items)


class TestWEKATraceFormat:
    @pytest.mark.regression
    def test_format_registered_with_deserializer(self, tmp_path: Path):
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": [{"t": 0, "in": 10,'
            '"out": 5, "hash_ids": []}]}\n',
        )
        DatasetDeserializerFactory.deserialize(
            config=WEKATraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=ascending_processor,
            random_seed=42,
        )

    @pytest.fixture
    def default_block_size(self, tmp_path: Path) -> int:
        return WEKATraceFormatArgs(
            source=trace_file_source(tmp_path)
        ).hash_id_block_size

    @pytest.fixture
    def deserializer(self) -> TraceDatasetDeserializer:
        return TraceDatasetDeserializer()

    def deserialize(self, deserializer, data, **kwargs):
        col_kwargs = get_from_kwargs(
            (
                "conversation_id_column",
                "timestamp_column",
                "prompt_tokens_column",
                "output_tokens_column",
                "duration_column",
                "hash_ids_column",
                "hash_id_block_size",
                "tools",
                "tool_response_tokens",
                "tool_response_tokens_stdev",
                "tool_response_tokens_min",
                "tool_response_tokens_max",
                "max_context_len",
                "calculate_requeue_delay",
            ),
            kwargs,
        )
        config = WEKATraceFormatArgs(source=trace_file_source(data), **col_kwargs)
        return deserializer(
            config=config,
            processor_factory=ascending_processor,
            random_seed=42,
        )

    @pytest.mark.smoke
    def test_honors_custom_column_names(self, tmp_path: Path, deserializer):
        n_rows = 1
        n_virtual_rows = 3
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("conv_id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("timestamp", lambda i: i),
                    TraceColumnGenerator("input_tokens", lambda i: i + 1),
                    TraceColumnGenerator("generated_tokens", lambda i: (i + 1) * 10),
                    TraceColumnGenerator("ids", lambda _: []),
                ],
            ),
        )
        self.deserialize(
            deserializer,
            trace,
            conversation_id_column="conv_id",
            timestamp_column="timestamp",
            prompt_tokens_column="input_tokens",
            output_tokens_column="generated_tokens",
            hash_ids_column="ids",
        )

    @pytest.mark.smoke
    def test_custom_hash_id_block_size(self, tmp_path: Path, deserializer):
        n_rows = 1
        n_virtual_rows = 1
        n_in = 1000
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda i: i + 1),
                    # Would throw a DataNotSupportedError with default block size 64
                    # See row validation in trace_weka.py
                    TraceColumnGenerator("hash_ids", lambda _: [1, 2, 3, 4, 5]),
                ],
            ),
        )
        self.deserialize(deserializer, trace, hash_id_block_size=n_in / 5)

    @pytest.mark.smoke
    def test_generates_large_trace_prompts(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        random.seed(0)
        n_rows = 1
        n_virtual_rows = 25
        prompt_lengths = [random.randint(2000, 100000) for _ in range(n_virtual_rows)]
        output_lengths = [random.randint(3, 800) for _ in range(n_virtual_rows)]
        times = [0.0, 0.5, 1.0, 2.0]
        timestamps = [
            times[int(i / n_virtual_rows * len(times))] for i in range(n_virtual_rows)
        ]
        hash_ids = make_valid_hash_ids(prompt_lengths, default_block_size)
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: timestamps[i]),
                    TraceColumnGenerator("in", lambda i: prompt_lengths[i]),
                    TraceColumnGenerator("out", lambda i: output_lengths[i]),
                    TraceColumnGenerator("hash_ids", lambda i: hash_ids[i]),
                ],
            ),
        )
        processor = ascending_processor()
        ds = self.deserialize(deserializer, trace)
        conv = load_graph_turns(next(iter(ds)))
        for i, turn in enumerate(conv):
            n_in = turn.columns["prompt_tokens_count_column"][0]
            assert n_in == prompt_lengths[i]
            assert turn.columns["output_tokens_count_column"][0] == output_lengths[i]

            actual_length = len(processor.encode(turn.columns["text_column"][0]))
            if actual_length != n_in:
                pytest.fail(f"{actual_length} != {n_in}")

    @pytest.mark.smoke
    def test_prompt_matching_or_bordering_block_size(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        n_rows = 1
        n_virtual_rows = 3
        n_in = list(range(default_block_size - 1, default_block_size + 2))
        hash_ids = make_valid_hash_ids(n_in, default_block_size)
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda i: n_in[i]),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: hash_ids[i]),
                ],
            ),
        )
        processor = ascending_processor()
        ds = self.deserialize(deserializer, trace)
        conv = load_graph_turns(next(iter(ds)))
        for turn in conv:
            in_cnt = turn.columns["prompt_tokens_count_column"][0]
            actual_length = len(processor.encode(turn.columns["text_column"][0]))
            if actual_length != in_cnt:
                pytest.fail(f"{actual_length} != {in_cnt}")

    @pytest.mark.sanity
    def test_removes_partially_filled_hash_ids(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        n_rows = 1
        n_virtual_rows = 2
        n_in = default_block_size + 1
        hash_ids = make_valid_hash_ids([n_in], default_block_size)[0]
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda i: i),
                    TraceColumnGenerator("hash_ids", lambda i: hash_ids + [i + 2]),
                ],
            ),
        )
        processor = ascending_processor()
        ds = self.deserialize(deserializer, trace)
        conv = load_graph_turns(next(iter(ds)))
        for turn in conv:
            in_cnt = turn.columns["prompt_tokens_count_column"][0]
            actual_length = len(processor.encode(turn.columns["text_column"][0]))
            if actual_length != in_cnt:
                pytest.fail(f"{actual_length} != {in_cnt}")

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("content", "match"),
        [
            (
                (
                    '{"id": "conv0", "requests": [[{"t": 0, "in": 10,'
                    '"out": 5, "hash_ids": []}]]}\n'
                ),
                "Failed to find requests",
            ),
            (
                '{"id": "conv0", "requests": []}\n',
                "requests was empty",
            ),
        ],
    )
    def test_trace_validation_raises(
        self, tmp_path: Path, deserializer, content, match
    ):
        trace = write_trace(tmp_path, content)
        with pytest.raises(DataNotSupportedError, match=match):
            self.deserialize(deserializer, trace)

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("content", "match"),
        [
            (
                (
                    '{"id": "conv0", "requests": [{"t": 0, "in": 10,'
                    '"out": 5, "hash_ids": [-1]}]}\n'
                ),
                "non-negative",
            ),
            (
                (
                    '{"id": "conv0", "requests": [{"t": 0, "in": 1024,'
                    '"out": 5, "hash_ids": [1]}]}\n'
                ),
                "given 1 blocks",
            ),
        ],
    )
    def test_trace_row_validation_raises(
        self, tmp_path: Path, deserializer, content, match
    ):
        """Row-level validation runs during iteration, not at deserialize.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(tmp_path, content)
        ds = self.deserialize(deserializer, trace)
        with pytest.raises(InvalidRowError, match=match):
            next(iter(ds))

    @pytest.mark.sanity
    def test_trace_row_validation_raises_on_later_conversation(
        self, tmp_path: Path, deserializer
    ):
        """A later conversation that omitted hash_ids fails when that row is iterated.

        HuggingFace unifies nested request schemas, so the missing field is
        ``None`` rather than a missing key.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": [{"t": 0, "in": 10, "out": 5,'
            '"hash_ids": [], "model": "a", "ttft": 0.5}]}\n'
            '{"id": "conv1", "requests": [{"t": 0, "in": 10, "out": 5,'
            '"model": "a"}]}\n',
        )
        ds = self.deserialize(deserializer, trace)
        row_iter = iter(ds)
        next(row_iter)
        with pytest.raises(InvalidRowError, match="hash_ids"):
            next(row_iter)

    @pytest.mark.regression
    def test_rejects_empty_conversation_after_first_row(
        self, tmp_path: Path, deserializer
    ):
        """Skip an empty nested conversation when iterating after the first row.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": [{"t": 0, "in": 10, '
            '"out": 5, "hash_ids": []}]}\n'
            '{"id": "conv1", "requests": []}\n',
        )
        ds = self.deserialize(deserializer, trace)
        row_iter = iter(ds)
        next(row_iter)
        with pytest.raises(InvalidRowError, match="no API requests to replay"):
            next(row_iter)

    @pytest.mark.regression
    def test_accepts_spec_metadata_on_request_records(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """Accept WEKA request records carrying the fields the specification defines.

        Those are model, type, input_types, output_types and stop on every
        record, plus api_time, ttft and think_time, which are optional.

        ## WRITTEN BY AI ##
        """
        first_in = 2 * default_block_size
        second_in = 3 * default_block_size
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "hash_id_scope": "local", "requests": ['
            f'{{"t": 0.0, "type": "s", "model": "a", "in": {first_in}, "out": 205, '
            '"hash_ids": [1, 2], "input_types": ["text"], '
            '"output_types": ["thinking", "tool_use"], "stop": "tool_use", '
            '"api_time": 4.87, "ttft": 0.5, "think_time": 0.0}, '
            f'{{"t": 17.0, "type": "n", "model": "a", "in": {second_in}, "out": 82, '
            '"hash_ids": [1, 2, 3], "input_types": ["tool_result"], '
            '"output_types": ["tool_use"], "stop": "tool_use", '
            '"api_time": 2.87}]}\n',
        )
        ds = self.deserialize(deserializer, trace)
        turns = load_graph_turns(next(iter(ds)))
        assert len(turns) == 2
        assert [turn.columns["prompt_tokens_count_column"][0] for turn in turns] == [
            first_in,
            second_in,
        ]
        assert [turn.columns["output_tokens_count_column"][0] for turn in turns] == [
            205,
            82,
        ]
        assert [turn.columns["relative_timestamp_column"][0] for turn in turns] == [
            0.0,
            17.0,
        ]
        assert [
            turn.columns["request_duration_column"][0] for turn in turns
        ] == pytest.approx([4.87, 2.87])

    @pytest.mark.sanity
    def test_custom_duration_column_maps_to_request_duration(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """A custom duration column overrides the WEKA api_time default.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            f'{{"t": 0.0, "in": {2 * default_block_size}, "out": 5, '
            '"hash_ids": [1, 2], "input_types": ["text"], '
            '"api_time": 4.0, "elapsed": 2.5}]}\n',
        )
        ds = self.deserialize(deserializer, trace, duration_column="elapsed")
        turns = load_graph_turns(next(iter(ds)))
        assert [
            turn.columns["request_duration_column"][0] for turn in turns
        ] == pytest.approx([2.5])

    @pytest.mark.sanity
    def test_derives_requeue_delay_from_timestamps(self, tmp_path: Path, deserializer):
        """Multi-turn gaps become parent requeue delays by default.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            '{"t": 0.0, "in": 128, "out": 5, "hash_ids": [1, 2], '
            '"input_types": ["text"], "api_time": 1.0}, '
            '{"t": 5.0, "in": 128, "out": 5, "hash_ids": [1, 2], '
            '"input_types": ["text"], "api_time": 2.0}, '
            '{"t": 15.0, "in": 128, "out": 5, "hash_ids": [1, 2], '
            '"input_types": ["text"]}]}\n',
        )
        turns = load_graph_turns(next(iter(self.deserialize(deserializer, trace))))

        assert [turn.node_id for turn in turns] == ["main_0", "main_1", "main_2"]
        assert turns[0].columns["requeue_delay_column"] == pytest.approx([4.0])
        assert turns[1].columns["requeue_delay_column"] == pytest.approx([8.0])
        assert "requeue_delay_column" not in turns[2].columns

    @pytest.mark.sanity
    def test_derive_requeue_delay_can_be_disabled(self, tmp_path: Path, deserializer):
        """Disabling the option leaves trace turns with no derived delay.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            '{"t": 0.0, "in": 128, "out": 5, "hash_ids": [1, 2], '
            '"input_types": ["text"], "api_time": 1.0}, '
            '{"t": 5.0, "in": 128, "out": 5, "hash_ids": [1, 2], '
            '"input_types": ["text"]}]}\n',
        )
        turns = load_graph_turns(
            next(
                iter(
                    self.deserialize(deserializer, trace, calculate_requeue_delay=False)
                )
            )
        )

        assert all("requeue_delay_column" not in turn.columns for turn in turns)

    @pytest.mark.sanity
    def test_negative_api_time_raises(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """A negative recorded duration is rejected during row validation.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            f'{{"t": 0.0, "in": {default_block_size}, "out": 5, '
            '"hash_ids": [1], "input_types": ["text"], "api_time": -1.0}]}\n',
        )
        ds = self.deserialize(deserializer, trace)
        with pytest.raises(InvalidRowError, match="non-negative"):
            next(iter(ds))

    @pytest.mark.sanity
    def test_incompatible_encoding_raises(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        n_rows = 1
        n_virtual_rows = 2
        n_in = default_block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        ds = deserializer(
            config=WEKATraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=ascending_processor,
            random_seed=42,
        )
        with pytest.raises(ValueError, match="generate distinct"):
            load_graph_turns(next(iter(ds)))

    @pytest.mark.smoke
    def test_token_block_distinctness(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        n_rows = 1
        n_virtual_rows = 4
        n_in = default_block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        ds = deserializer(
            config=WEKATraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        conv = load_graph_turns(next(iter(ds)))
        root_blocks, sibling_blocks = zip(
            *[
                (
                    turn.columns["text_column"][0][: n_in // 2],
                    turn.columns["text_column"][0][n_in // 2 :],
                )
                for turn in conv
            ],
            strict=False,
        )
        assert all_equal(root_blocks)
        assert all_distinct(sibling_blocks)

    @pytest.mark.smoke
    def test_multi_conversation_keeps_zero_when_traces_start_together(
        self, tmp_path: Path, deserializer
    ):
        """Conversations that already start at t=0 stay at t=0 on the shared timeline.

        ## WRITTEN BY AI ##
        """
        n_rows = 2
        n_virtual_rows = 3
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: 10),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda _: []),
                ],
            ),
        )
        ds = self.deserialize(deserializer, trace)
        ds_iter = iter(ds)
        conv1 = load_graph_turns(next(ds_iter))
        conv2 = load_graph_turns(next(ds_iter))
        timestamps1 = [turn.columns["relative_timestamp_column"][0] for turn in conv1]
        timestamps2 = [turn.columns["relative_timestamp_column"][0] for turn in conv2]
        assert timestamps1[0] == 0.0
        assert timestamps1[1] != 0.0
        assert timestamps2[0] == 0.0

    @pytest.mark.smoke
    def test_multi_conversation_keeps_later_start_on_shared_timeline(
        self, tmp_path: Path, deserializer
    ):
        """A later conversation keeps its recorded offset from the dataset origin.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "stall",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {"t": 70.0, "in": 10, "out": 5, "hash_ids": []},
                    ],
                }
            )
            + "\n"
            + json.dumps(
                {
                    "id": "quick",
                    "requests": [
                        {"t": 71.0, "in": 10, "out": 5, "hash_ids": []},
                        {"t": 71.5, "in": 10, "out": 5, "hash_ids": []},
                    ],
                }
            )
            + "\n",
        )
        ds = self.deserialize(deserializer, trace)
        ds_iter = iter(ds)
        conv1 = load_graph_turns(next(ds_iter))
        conv2 = load_graph_turns(next(ds_iter))
        timestamps1 = [turn.columns["relative_timestamp_column"][0] for turn in conv1]
        timestamps2 = [turn.columns["relative_timestamp_column"][0] for turn in conv2]
        assert timestamps1 == pytest.approx([0.0, 70.0])
        assert timestamps2 == pytest.approx([71.0, 71.5])

    @pytest.mark.smoke
    def test_earlier_conversation_warns_and_resets_origin(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """An earlier later-row timestamp warns; already-emitted graphs stay put.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "late_first",
                    "requests": [
                        {"t": 100.0, "in": 10, "out": 5, "hash_ids": []},
                        {"t": 110.0, "in": 10, "out": 5, "hash_ids": []},
                    ],
                }
            )
            + "\n"
            + json.dumps(
                {
                    "id": "early_second",
                    "requests": [
                        {"t": 50.0, "in": 10, "out": 5, "hash_ids": []},
                        {"t": 60.0, "in": 10, "out": 5, "hash_ids": []},
                    ],
                }
            )
            + "\n",
        )
        ds = self.deserialize(deserializer, trace)
        ds_iter = iter(ds)
        conv1 = load_graph_turns(next(ds_iter))
        conv2 = load_graph_turns(next(ds_iter))
        timestamps1 = [turn.columns["relative_timestamp_column"][0] for turn in conv1]
        timestamps2 = [turn.columns["relative_timestamp_column"][0] for turn in conv2]
        assert timestamps1 == pytest.approx([0.0, 10.0])
        assert timestamps2 == pytest.approx([0.0, 10.0])
        logot.assert_logged(
            warning(
                "WEKA conversation 'early_second' starts earlier than previously "
                "seen timestamps; the dataset is not ordered "
                "chronologically, so relative timestamps of "
                "conversations will be misaligned"
            )
        )

    @pytest.mark.sanity
    def test_max_context_len_discards_conversation_when_first_turn_exceeds(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """
        Skip a conversation whose first turn already exceeds the token budget.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            '{"t": 0, "in": 30, "out": 30, "hash_ids": []}, '
            '{"t": 1, "in": 1, "out": 1, "hash_ids": []}]}\n',
        )
        ds = self.deserialize(deserializer, trace, max_context_len=50)
        assert list(ds) == []
        logot.assert_logged(
            debug(
                "WEKA conversation 'conv0' truncated: discarding 2 "
                "turn(s) starting at node 'main_0' (turn tokens=60, running=0)"
            )
        )

    @pytest.mark.sanity
    def test_max_context_len_truncates_at_overflow_using_trace_origin(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """
        Drop the overflowing turn and later turns. Relative timestamps stay on
        the dataset origin, which is taken from every request time.

        ## WRITTEN BY AI ##
        """
        # Emit order is 100, then 40, then 0. The last turn exceeds the budget
        # and is dropped, but it still sets the dataset origin to 0.
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            '{"t": 100.0, "in": 10, "out": 10, "hash_ids": []}, '
            '{"t": 40.0, "in": 10, "out": 5, "hash_ids": []}, '
            '{"t": 0.0, "in": 100, "out": 100, "hash_ids": []}]}\n',
        )
        ds = self.deserialize(deserializer, trace, max_context_len=40)
        turns = load_graph_turns(next(iter(ds)))
        assert [turn.node_id for turn in turns] == ["main_0", "main_1"]
        assert [turn.columns["relative_timestamp_column"][0] for turn in turns] == [
            100.0,
            40.0,
        ]
        logot.assert_logged(
            debug(
                "WEKA conversation 'conv0' truncated: discarding 1 "
                "turn(s) starting at node 'main_2' (turn tokens=200, running=35)"
            )
        )

    @pytest.mark.regression
    def test_max_context_len_unset_keeps_every_turn(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """
        Leave conversations unchanged when no context-length cap is configured.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"id": "conv0", "requests": ['
            '{"t": 100.0, "in": 10, "out": 10, "hash_ids": []}, '
            '{"t": 40.0, "in": 10, "out": 5, "hash_ids": []}, '
            '{"t": 0.0, "in": 100, "out": 100, "hash_ids": [1]}]}\n',
        )
        ds = self.deserialize(deserializer, trace)
        turns = load_graph_turns(next(iter(ds)))
        assert [turn.node_id for turn in turns] == ["main_0", "main_1", "main_2"]
        assert [turn.columns["relative_timestamp_column"][0] for turn in turns] == [
            100.0,
            40.0,
            0.0,
        ]
        logot.assert_not_logged(
            debug(
                "WEKA conversation '%s' truncated: discarding %d "
                "turn(s) starting at node '%s' (turn tokens=%d, running=%d)"
            )
        )

    @pytest.mark.sanity
    @pytest.mark.parametrize("hash_id_scope", [None, "global"])
    def test_multi_conversation_global_hash_id_scope_reuses_blocks(
        self,
        tmp_path: Path,
        deserializer,
        default_block_size,
        hash_id_scope: str | None,
    ):
        """Unset and explicit global scope share hash ID token blocks across
        conversations.

        ## WRITTEN BY AI ##
        """
        n_rows = 2
        n_virtual_rows = 2
        n_in = default_block_size * 2
        non_wrapper = [TraceColumnGenerator("id", lambda i: f'"conv{i}"')]
        if hash_id_scope is not None:
            non_wrapper.append(
                TraceColumnGenerator("hash_id_scope", lambda _: f'"{hash_id_scope}"')
            )
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                non_wrapper,
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        ds = deserializer(
            config=WEKATraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        ds_iter = iter(ds)
        conv1 = load_graph_turns(next(ds_iter))
        conv2 = load_graph_turns(next(ds_iter))
        prompts1 = [turn.columns["text_column"][0] for turn in conv1]
        prompts2 = [turn.columns["text_column"][0] for turn in conv2]
        root_blocks = [prompt[: n_in // 2] for prompt in prompts1 + prompts2]
        assert all_equal(root_blocks)
        assert prompts1 == prompts2

    @pytest.mark.sanity
    def test_multi_conversation_local_hash_id_scope_isolates_blocks(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """Local scope discards hash ID token blocks after each conversation.

        ## WRITTEN BY AI ##
        """
        n_rows = 2
        n_virtual_rows = 2
        n_in = default_block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [
                    TraceColumnGenerator("id", lambda i: f'"conv{i}"'),
                    TraceColumnGenerator("hash_id_scope", lambda _: '"local"'),
                ],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        ds = deserializer(
            config=WEKATraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        ds_iter = iter(ds)
        conv1 = load_graph_turns(next(ds_iter))
        conv2 = load_graph_turns(next(ds_iter))
        prompts1 = [turn.columns["text_column"][0] for turn in conv1]
        prompts2 = [turn.columns["text_column"][0] for turn in conv2]
        assert prompts1[0] != prompts2[0]
        assert prompts1[0][: n_in // 2] == prompts1[1][: n_in // 2]

    @pytest.mark.regression
    def test_mixed_hash_id_scopes(self, tmp_path: Path) -> None:
        """Global hashes survive local rows, whose turns share only local hashes.

        ## WRITTEN BY AI ##
        """
        rows = []
        for index, scope in enumerate(["global", "local", None, "local", "global"]):
            row = {
                "id": f"conv{index}",
                "requests": [
                    {"t": turn, "in": 4, "out": 2, "hash_ids": [1]} for turn in range(2)
                ],
            }
            if scope is not None:
                row["hash_id_scope"] = scope
            rows.append(row)
        trace = write_trace(tmp_path, "\n".join(json.dumps(row) for row in rows))
        dataset = DatasetDeserializerFactory.deserialize(
            config=WEKATraceFormatArgs(
                source=trace_file_source(trace), hash_id_block_size=4
            ),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        prompts = [
            [turn.columns["text_column"][0] for turn in load_graph_turns(row)]
            for row in dataset
        ]
        assert all(first == second for first, second in prompts)
        assert prompts[0] == prompts[2] == prompts[4]
        assert prompts[1] != prompts[0]
        assert prompts[3] != prompts[0]
        assert prompts[1] != prompts[3]

    @pytest.mark.sanity
    def test_copies_global_hash_id_scope_reuses_within_pass(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """Global hash IDs reuse token blocks within a copies pass and differ across.

        ## WRITTEN BY AI ##
        """
        n_rows = 2
        n_virtual_rows = 2
        n_in = default_block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        source = trace_file_source(trace)
        baseline = deserializer(
            config=WEKATraceFormatArgs(source=source),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        baseline_prompts = [
            [turn.columns["text_column"][0] for turn in load_graph_turns(row)]
            for row in baseline
        ]
        copied = deserializer(
            config=WEKATraceFormatArgs(source=source, copies=2),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        copied_prompts = [
            [turn.columns["text_column"][0] for turn in load_graph_turns(row)]
            for row in copied
        ]
        assert len(copied_prompts) == n_rows * 2
        pass0 = copied_prompts[:n_rows]
        pass1 = copied_prompts[n_rows:]
        assert pass0 == baseline_prompts
        assert pass0[0] == pass0[1]
        assert pass1[0] == pass1[1]
        assert pass0[0] != pass1[0]

    @pytest.mark.sanity
    def test_copies_local_hash_id_scope_isolates_per_conversation(
        self, tmp_path: Path, deserializer, default_block_size
    ):
        """Local scope stays isolated per conversation on every copies pass.

        ## WRITTEN BY AI ##
        """
        n_rows = 2
        n_virtual_rows = 2
        n_in = default_block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                n_rows,
                n_virtual_rows,
                [
                    TraceColumnGenerator("id", lambda i: f'"conv{i}"'),
                    TraceColumnGenerator("hash_id_scope", lambda _: '"local"'),
                ],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        copied = deserializer(
            config=WEKATraceFormatArgs(source=trace_file_source(trace), copies=2),
            processor_factory=compatible_processor,
            random_seed=42,
        )
        copied_prompts = [
            [turn.columns["text_column"][0] for turn in load_graph_turns(row)]
            for row in copied
        ]
        pass0 = copied_prompts[:n_rows]
        pass1 = copied_prompts[n_rows:]
        assert pass0[0][0] != pass0[1][0]
        assert pass0[0][0][: n_in // 2] == pass0[0][1][: n_in // 2]
        assert pass1[0][0] != pass1[1][0]
        assert pass0[0] != pass1[0]

    @pytest.mark.sanity
    def test_zero_prompt_tokens_empty_hash_ids(self, tmp_path: Path, deserializer):
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                1,
                1,
                [TraceColumnGenerator("id", lambda _: '"conv0"')],
                [
                    TraceColumnGenerator("t", lambda _: 0.0),
                    TraceColumnGenerator("in", lambda _: 0),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda _: []),
                ],
            ),
        )
        ds = self.deserialize(deserializer, trace)
        conv = load_graph_turns(next(iter(ds)))
        turns = list(conv)
        assert turns[0].columns["prompt_tokens_count_column"][0] == 0
        assert turns[0].columns["output_tokens_count_column"][0] == 5
        assert turns[0].node_id == "main_0"
        assert turns[0].agent_id == "default"

    @pytest.mark.smoke
    def test_subagent_spawns_and_joins_parent(self, tmp_path: Path, deserializer):
        """A declared subagent chain spawns from the preceding parent and
        joins the following parent turn.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {"t": 0.0, "in": 8, "out": 2, "hash_ids": []},
                                {"t": 0.5, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 10.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "sa_0_0", "sa_0_1", "main_1"}
        assert turns["main_0"].agent_id == "default"
        assert turns["sa_0_0"].agent_id == "explore"
        assert turns["sa_0_1"].agent_id == "explore"
        assert turns["sa_0_0"].parents[0].parent_node_id == "main_0"
        assert turns["sa_0_0"].parents[0].history_context == "new"
        assert turns["sa_0_1"].parents[0].parent_node_id == "sa_0_0"
        assert turns["sa_0_1"].parents[0].history_context == "full"
        main_1_parents = {
            parent.parent_node_id: parent.history_context
            for parent in turns["main_1"].parents
        }
        assert main_1_parents == {"main_0": "full", "sa_0_1": "last"}

    @pytest.mark.smoke
    def test_parallel_subagents_share_spawn_and_join(
        self, tmp_path: Path, deserializer
    ):
        """Adjacent subagents between the same parent turns run in parallel.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "agentA",
                            "requests": [
                                {"t": 0.0, "in": 8, "out": 2, "hash_ids": []},
                                {"t": 0.4, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "agentB",
                            "requests": [
                                {"t": 0.0, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 10.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["sa_0_0"].agent_id == "agentA"
        assert turns["sa_1_0"].agent_id == "agentB"
        assert turns["sa_0_0"].parents[0].parent_node_id == "main_0"
        assert turns["sa_0_0"].parents[0].history_context == "new"
        assert turns["sa_1_0"].parents[0].parent_node_id == "main_0"
        assert turns["sa_1_0"].parents[0].history_context == "new"
        sa_parent_ids = {
            parent.parent_node_id for parent in turns["sa_0_0"].parents
        } | {parent.parent_node_id for parent in turns["sa_1_0"].parents}
        assert "sa_0_0" not in {
            parent.parent_node_id for parent in turns["sa_1_0"].parents
        }
        assert "sa_1_0" not in {
            parent.parent_node_id for parent in turns["sa_0_0"].parents
        }
        assert sa_parent_ids == {"main_0"}
        main_1_parents = {
            parent.parent_node_id: parent.history_context
            for parent in turns["main_1"].parents
        }
        assert main_1_parents == {
            "main_0": "full",
            "sa_0_1": "last",
            "sa_1_0": "last",
        }

    @pytest.mark.sanity
    def test_nested_subagent_preserves_file_order(self, tmp_path: Path, deserializer):
        """A nested subagent spawns from the preceding inner API row.

        Inner timestamps that would sort the nested group first must not
        move it; file order is topology at every nesting level.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {"t": 10.0, "in": 8, "out": 2, "hash_ids": []},
                                {
                                    "t": 1.0,
                                    "type": "subagent",
                                    "agent_id": "nested",
                                    "requests": [
                                        {"t": 1.0, "in": 6, "out": 2, "hash_ids": []},
                                    ],
                                },
                                {"t": 11.0, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 20.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "sa_0_0", "sa_1_0", "sa_0_1", "main_1"}
        assert turns["sa_0_0"].agent_id == "explore"
        assert turns["sa_1_0"].agent_id == "nested"
        assert turns["sa_0_0"].parents[0].parent_node_id == "main_0"
        assert turns["sa_0_0"].parents[0].history_context == "new"
        assert turns["sa_1_0"].parents[0].parent_node_id == "sa_0_0"
        assert turns["sa_1_0"].parents[0].history_context == "new"
        sa_0_1_parents = {
            parent.parent_node_id: parent.history_context
            for parent in turns["sa_0_1"].parents
        }
        assert sa_0_1_parents == {"sa_0_0": "full", "sa_1_0": "last"}
        main_1_parents = {
            parent.parent_node_id: parent.history_context
            for parent in turns["main_1"].parents
        }
        assert main_1_parents == {"main_0": "full", "sa_0_1": "last"}

    @pytest.mark.sanity
    def test_empty_inner_subagent_requests_are_skipped(
        self, tmp_path: Path, deserializer
    ):
        """A subagent group with no inner API rows is omitted.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [],
                        },
                        {"t": 2.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "main_1"}
        assert [parent.parent_node_id for parent in turns["main_1"].parents] == [
            "main_0"
        ]

    @pytest.mark.sanity
    def test_subagent_without_preceding_parent_is_independent_root(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """A leading subagent is replayed as a root and the next parent joins it.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {"t": 0.0, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 10.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["sa_0_0"].parents == []
        main_parents = {
            parent.parent_node_id: parent.history_context
            for parent in turns["main_0"].parents
        }
        assert main_parents == {"sa_0_0": "last"}
        logot.assert_logged(
            warning(
                "WEKA subagent 'explore' in conversation 'conv0' has no "
                "preceding parent turn; replaying as an independent root"
            )
        )

    @pytest.mark.sanity
    def test_inner_timestamps_relative_to_spawn(self, tmp_path: Path, deserializer):
        """Inner t smaller than spawn t is treated as relative to spawn.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 100.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {"t": 0.0, "in": 8, "out": 2, "hash_ids": []},
                                {"t": 3.0, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 200.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["main_0"].columns["relative_timestamp_column"][0] == 0.0
        assert turns["sa_0_0"].columns["relative_timestamp_column"][0] == 100.0
        assert turns["sa_0_1"].columns["relative_timestamp_column"][0] == 103.0
        assert turns["main_1"].columns["relative_timestamp_column"][0] == 200.0

    @pytest.mark.sanity
    def test_inner_timestamps_absolute_when_not_before_spawn(
        self, tmp_path: Path, deserializer
    ):
        """Inner t on the parent timeline is left as absolute.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 100.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {"t": 100.0, "in": 8, "out": 2, "hash_ids": []},
                                {"t": 103.0, "in": 8, "out": 2, "hash_ids": []},
                            ],
                        },
                        {"t": 200.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["sa_0_0"].columns["relative_timestamp_column"][0] == 100.0
        assert turns["sa_0_1"].columns["relative_timestamp_column"][0] == 103.0

    @pytest.mark.sanity
    def test_subagent_entries_do_not_fail_validation(
        self, tmp_path: Path, deserializer
    ):
        """Subagent marker rows lack in/out/hash_ids and must still load.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [{"t": 0.0, "in": 8, "out": 2, "hash_ids": []}],
                        },
                        {"t": 2.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = load_graph_turns(next(iter(ds)))
        assert len(turns) == 3

    @pytest.mark.sanity
    def test_overlap_warns_on_same_chain(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """Consecutive turns of one agent that overlap in time are logged at debug.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "api_time": 5.0,
                        },
                        {"t": 1.0, "in": 10, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        load_graph_turns(next(iter(ds)))
        logot.assert_logged(
            debug(
                "WEKA conversation 'conv0' agent 'default' has overlapping requests: "
                "the request at t=0.0 will run until t=5.0, which is after "
                "the next request at t=1.0; they will be serialized on "
                "this chain"
            )
        )

    @pytest.mark.sanity
    def test_overlap_does_not_warn_for_parallel_subagents(
        self, tmp_path: Path, deserializer, logot: Logot
    ):
        """Parallel subagents may share timestamps without an overlap debug log.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "agentA",
                            "requests": [{"t": 0.0, "in": 8, "out": 2, "hash_ids": []}],
                        },
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "agentB",
                            "requests": [{"t": 0.0, "in": 8, "out": 2, "hash_ids": []}],
                        },
                        {"t": 10.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        load_graph_turns(next(iter(ds)))
        logot.assert_not_logged(
            debug("WEKA conversation '%s' agent '%s' has overlapping requests: %s")
        )

    @pytest.mark.smoke
    def test_tool_use_then_tool_result_maps_to_call_and_injection(
        self, tmp_path: Path, deserializer
    ):
        """stop=tool_use then input_types=tool_result become call then injection.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["text"],
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 8,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["tool_result"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "main_1"}
        assert turns["main_0"].columns["turn_type_column"] == ["client_tool_call"]
        assert json.loads(turns["main_0"].columns["tools_column"][0]) == (
            DEFAULT_SYNTHETIC_TOOLS
        )
        assert "tool_response_column" not in turns["main_0"].columns
        assert turns["main_1"].columns["turn_type_column"] == [
            "tool_response_injection"
        ]
        assert turns["main_1"].columns["tool_response_column"] == [
            settings.default_synthetic_tool_response
        ]
        assert "tools_column" not in turns["main_1"].columns

    @pytest.mark.smoke
    def test_tool_result_with_tool_use_stop_keeps_tools_on_injection(
        self, tmp_path: Path, deserializer
    ):
        """tool_result + stop=tool_use is an injection that still carries tools.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["text"],
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["tool_result"],
                        },
                        {
                            "t": 2.0,
                            "in": 14,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["tool_result"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "main_1", "main_2"}
        assert turns["main_0"].columns["turn_type_column"] == ["client_tool_call"]
        assert turns["main_1"].columns["turn_type_column"] == [
            "tool_response_injection"
        ]
        assert "tools_column" in turns["main_1"].columns
        assert turns["main_1"].columns["tool_response_column"] == [
            settings.default_synthetic_tool_response
        ]
        assert turns["main_2"].columns["turn_type_column"] == [
            "tool_response_injection"
        ]
        assert "tools_column" not in turns["main_2"].columns

    @pytest.mark.sanity
    def test_tool_result_fallback_from_previous_stop(
        self, tmp_path: Path, deserializer
    ):
        """After stop=tool_use, a row without input_types is treated as injection.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "end_turn",
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["main_0"].columns["turn_type_column"] == ["client_tool_call"]
        assert turns["main_1"].columns["turn_type_column"] == [
            "tool_response_injection"
        ]

    @pytest.mark.sanity
    def test_trailing_unpaired_tool_use_does_not_invent_injection(
        self, tmp_path: Path, deserializer
    ):
        """A last-row tool_use stays a single client_tool_call with no extra node.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["text"],
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["text"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert set(turns) == {"main_0", "main_1"}
        assert "turn_type_column" not in turns["main_0"].columns
        assert turns["main_1"].columns["turn_type_column"] == ["client_tool_call"]
        assert "tool_response_column" not in turns["main_1"].columns

    @pytest.mark.sanity
    def test_end_turn_stays_standard(self, tmp_path: Path, deserializer):
        """stop=end_turn with text input does not set a tool-call turn type.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["text"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert "turn_type_column" not in turns["main_0"].columns
        assert "tools_column" not in turns["main_0"].columns

    @pytest.mark.sanity
    def test_subagent_inner_tool_use_is_classified(self, tmp_path: Path, deserializer):
        """Subagent inner stop=tool_use maps onto client_tool_call + injection.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {
                            "t": 1.0,
                            "type": "subagent",
                            "agent_id": "explore",
                            "requests": [
                                {
                                    "t": 0.0,
                                    "in": 8,
                                    "out": 2,
                                    "hash_ids": [],
                                    "stop": "tool_use",
                                    "input_types": ["text"],
                                },
                                {
                                    "t": 0.5,
                                    "in": 8,
                                    "out": 2,
                                    "hash_ids": [],
                                    "stop": "end_turn",
                                    "input_types": ["tool_result"],
                                },
                            ],
                        },
                        {"t": 10.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert turns["sa_0_0"].columns["turn_type_column"] == ["client_tool_call"]
        assert turns["sa_0_1"].columns["turn_type_column"] == [
            "tool_response_injection"
        ]
        assert "turn_type_column" not in turns["main_0"].columns
        assert "turn_type_column" not in turns["main_1"].columns

    @pytest.mark.sanity
    def test_legacy_rows_without_stop_or_input_types_unchanged(
        self, tmp_path: Path, deserializer
    ):
        """Rows missing stop and input_types stay standard text turns.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {"t": 0.0, "in": 10, "out": 5, "hash_ids": []},
                        {"t": 1.0, "in": 12, "out": 5, "hash_ids": []},
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace)
        turns = load_graph_turns(next(iter(ds)))
        assert len(turns) == 2
        for turn in turns:
            assert "turn_type_column" not in turn.columns
            assert "tools_column" not in turn.columns
            assert "tool_response_column" not in turn.columns

    @pytest.mark.sanity
    def test_custom_tools_used_instead_of_default(self, tmp_path: Path, deserializer):
        """User-provided tools are attached instead of the placeholder schema.

        ## WRITTEN BY AI ##
        """
        custom_tools = [{"type": "function", "function": {"name": "custom_fn"}}]
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["text"],
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 8,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["tool_result"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace, tools=custom_tools)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        assert json.loads(turns["main_0"].columns["tools_column"][0]) == custom_tools
        assert turns["main_1"].columns["tool_response_column"] == [
            settings.default_synthetic_tool_response
        ]

    @pytest.mark.sanity
    def test_tool_response_tokens_sizes_injection(self, tmp_path: Path, deserializer):
        """tool_response_tokens generates a sized mock result like synthetic data.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            json.dumps(
                {
                    "id": "conv0",
                    "requests": [
                        {
                            "t": 0.0,
                            "in": 10,
                            "out": 5,
                            "hash_ids": [],
                            "stop": "tool_use",
                            "input_types": ["text"],
                        },
                        {
                            "t": 1.0,
                            "in": 12,
                            "out": 8,
                            "hash_ids": [],
                            "stop": "end_turn",
                            "input_types": ["tool_result"],
                        },
                    ],
                }
            ),
        )
        ds = self.deserialize(deserializer, trace, tool_response_tokens=8)
        turns = {turn.node_id: turn for turn in load_graph_turns(next(iter(ds)))}
        raw = turns["main_1"].columns["tool_response_column"][0]
        assert raw != settings.default_synthetic_tool_response
        payload = json.loads(raw)
        assert "result" in payload
        assert payload["result"]

    @pytest.mark.regression
    def test_optional_nested_request_fields_do_not_fail_load(
        self, tmp_path: Path, deserializer
    ):
        """Conversations whose requests add optional fields still deserialize.

        Published WEKA dumps mix API and subagent objects in ``requests``
        and only some API rows include ``ttft``. HuggingFace's json loader
        infers schema from the first chunk and then fails to cast.

        ## WRITTEN BY AI ##
        """
        conv_without_ttft = {
            "id": "conv0",
            "requests": [
                {
                    "t": 0.0,
                    "type": "api",
                    "model": "m",
                    "in": 10,
                    "out": 5,
                    "hash_ids": [],
                    "input_types": ["text"],
                    "stop": "end_turn",
                    "api_time": 0.1,
                    "think_time": 0.0,
                },
                {
                    "t": 1.0,
                    "type": "subagent",
                    "agent_id": "explore",
                    "subagent_type": "explore",
                    "duration_ms": 10,
                    "total_tokens": 3,
                    "tool_use_count": 0,
                    "status": "ok",
                    "requests": [
                        {
                            "t": 0.0,
                            "type": "api",
                            "in": 8,
                            "out": 2,
                            "hash_ids": [],
                            "stop": "end_turn",
                        }
                    ],
                    "models": ["m"],
                    "tool_tokens": 1,
                    "system_tokens": 2,
                },
                {"t": 2.0, "in": 12, "out": 5, "hash_ids": []},
            ],
        }
        conv_with_ttft = {
            "id": "conv1",
            "requests": [
                {
                    "t": 3.0,
                    "type": "api",
                    "model": "m",
                    "in": 10,
                    "out": 5,
                    "hash_ids": [],
                    "input_types": ["text"],
                    "stop": "end_turn",
                    "api_time": 0.1,
                    "think_time": 0.0,
                    "ttft": 0.05,
                }
            ],
        }
        trace = write_trace(
            tmp_path,
            "\n".join(json.dumps(row) for row in (conv_without_ttft, conv_with_ttft))
            + "\n",
        )
        ds = self.deserialize(deserializer, trace)
        rows = list(ds)
        assert len(rows) == 2
        assert len(load_graph_turns(rows[0])) == 3
        assert len(load_graph_turns(rows[1])) == 1


class TestWEKATraceFormatArgsTools:
    """Validate WEKA tools and tool_response_tokens fields.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_defaults_use_placeholder_tools(self, tmp_path: Path):
        """Unset tools falls back to the synthetic placeholder at replay time.

        ## WRITTEN BY AI ##
        """
        config = WEKATraceFormatArgs(source=trace_file_source(tmp_path))
        assert config.tools is None
        assert config.tool_response_tokens is None

    @pytest.mark.sanity
    def test_custom_tools_accepted(self, tmp_path: Path):
        """Custom OpenAI-format tools are stored on the config.

        ## WRITTEN BY AI ##
        """
        custom_tools = [{"type": "function", "function": {"name": "my_func"}}]
        config = WEKATraceFormatArgs(
            source=trace_file_source(tmp_path), tools=custom_tools
        )
        assert config.tools == custom_tools

    @pytest.mark.sanity
    def test_tools_json_string_coerced(self, tmp_path: Path):
        """CLI JSON strings coerce to a list of tool dicts.

        ## WRITTEN BY AI ##
        """
        config = WEKATraceFormatArgs(
            source=trace_file_source(tmp_path),
            tools='[{"type":"function","function":{"name":"from_json"}}]',
        )
        assert config.tools == [{"type": "function", "function": {"name": "from_json"}}]

    @pytest.mark.sanity
    def test_tools_rejects_non_list(self, tmp_path: Path):
        """Non-list tools values are rejected.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError, match="tools must be a list"):
            WEKATraceFormatArgs(
                source=trace_file_source(tmp_path),
                tools={"name": "bad"},
            )  # type: ignore[arg-type]

    @pytest.mark.sanity
    def test_tool_response_tokens_require_mean(self, tmp_path: Path):
        """Distribution knobs require tool_response_tokens.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError, match="tool_response_tokens must be set"):
            WEKATraceFormatArgs(
                source=trace_file_source(tmp_path),
                tool_response_tokens_stdev=1,
            )


def concat_compatible_processor() -> Mock:
    """Like ``compatible_processor`` but with a concatenating decode.

    ``decode(a + b) == decode(a) + decode(b)`` holds, as it does for real
    byte-level BPE tokenizers, so the per-block decoded-text cache composes
    prompts byte-identically to decoding the full token list.
    """
    random.seed(0)
    proc = Mock()
    proc.encode.side_effect = lambda text, **_kwargs: [
        random.randint(0, 1000) for _ in range(len(text.split()))
    ]
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: "".join(
        f"<{t}>" for t in tokens
    )
    return proc


class TestReuseDecodedBlocks:
    def _run(self, trace: Path, *, block_size: int) -> list[str]:
        config = WEKATraceFormatArgs(
            source=trace_file_source(trace),
            hash_id_block_size=block_size,
        )
        ds = TraceDatasetDeserializer()(
            config=config,
            processor_factory=concat_compatible_processor,
            random_seed=42,
        )
        return [
            turn.columns["text_column"][0] for turn in load_graph_turns(next(iter(ds)))
        ]

    @pytest.mark.regression
    def test_decoded_blocks_reused_across_turns(self, tmp_path: Path):
        """Decoded-block reuse is always on and stable across a conversation's turns.

        Every turn shares hash id 1 as its first block, so with a concatenating
        tokenizer (the invariant real byte-level BPE tokenizers satisfy) all turns'
        prompts must begin with the same decoded first-block text while differing in
        their distinct second block. The run is also deterministic. Byte-exact
        equivalence to full-list decoding is covered by the
        ``create_prompt_from_hash_ids`` helper tests.

        ## WRITTEN BY AI ##
        """
        block_size = 64
        n_in = block_size * 2
        trace = write_trace(
            tmp_path,
            generate_weka_trace(
                1,
                4,
                [TraceColumnGenerator("id", lambda i: f'"conv{i}"')],
                [
                    TraceColumnGenerator("t", lambda i: i),
                    TraceColumnGenerator("in", lambda _: n_in),
                    TraceColumnGenerator("out", lambda _: 5),
                    TraceColumnGenerator("hash_ids", lambda i: [1, i + 2]),
                ],
            ),
        )
        prompts = self._run(trace, block_size=block_size)
        assert len(prompts) == 4
        # Deterministic across runs (stable cache output).
        assert self._run(trace, block_size=block_size) == prompts
        # Distinct second blocks -> every turn's prompt is distinct.
        assert len(set(prompts)) == 4
        # Shared first block (hash id 1) -> a common non-empty decoded prefix.
        shared = prompts[0]
        for prompt in prompts[1:]:
            limit = min(len(shared), len(prompt))
            idx = 0
            while idx < limit and shared[idx] == prompt[idx]:
                idx += 1
            shared = shared[:idx]
        assert shared
