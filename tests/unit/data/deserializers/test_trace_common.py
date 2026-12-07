import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from datasets import Dataset, IterableDataset
from faker import Faker
from pydantic import ValidationError

from guidellm.data.deserializers import (
    DataNotSupportedError,
    DatasetDeserializerFactory,
)
from guidellm.data.deserializers.trace_common import (
    TraceDatasetDeserializer,
    TraceFormatBase,
    TraceFormatRegistry,
    create_prompt_from_hash_ids,
    decode_prompt,
    generate_token_ids,
    tokenizer_supports_block_concat,
)
from guidellm.data.deserializers.trace_minimal import MinimalTraceFormat
from guidellm.data.deserializers.trace_session_timing import (
    TraceSessionTiming,
    derive_requeue_delays,
)
from guidellm.data.finalizers.generative import GenerativeRequestFinalizer
from guidellm.data.schemas import InvalidRowError
from guidellm.data.schemas.conversation_graph_data import (
    ConversationGraphData,
    ConversationTurnData,
)
from guidellm.scheduler.schemas.conversation_graph import GenerativeConversationGraph
from guidellm.schemas.data import FileDataArgs, MinimalTraceFormatArgs, TraceDataArgs
from guidellm.schemas.data.finalizers import GenerativeRequestFinalizerArgs
from tests.unit.data.deserializers.trace_test_utils import trace_file_source


def mock_processor() -> Mock:
    """Tokenizer where each whitespace-delimited word is one token."""
    proc = Mock()
    proc.encode.side_effect = lambda text, **_kwargs: list(range(len(text.split())))
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: " ".join(
        f"tok{t}" for t in tokens
    )
    return proc


@pytest.mark.parametrize(
    ("token_ids", "expected"),
    [
        ([], ""),
        ([0], "tok0"),
        ([1, 1], "tok1 tok1"),
        ([0, 2, 3, 2], "tok0 tok2 tok3 tok2"),
    ],
)
def test_decode_prompt(token_ids, expected):
    proc = mock_processor()
    assert decode_prompt(proc, token_ids) == expected


@pytest.mark.parametrize(
    ("token_count", "expected"),
    [
        (0, ()),
        (1, (0,)),
        (10, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)),
        (1000, tuple(range(1000))),
    ],
)
def test_generate_token_ids(token_count, expected):
    proc = mock_processor()
    faker = Faker()
    res = generate_token_ids(token_count, proc, faker)
    assert len(res) == len(expected)
    assert res == expected


@pytest.mark.sanity
def test_generate_token_ids_excludes_special_tokens():
    """A tokenizer that adds a BOS token must not leave it in the block, since
    decode_prompt drops special tokens and the block would come up short."""
    bos_token_id = 0
    proc = Mock()
    proc.encode.side_effect = lambda text, add_special_tokens=True: (
        ([bos_token_id] if add_special_tokens else [])
        + list(range(1, len(text.split()) + 1))
    )

    res = generate_token_ids(5, proc, Faker())

    assert bos_token_id not in res
    assert res == (1, 2, 3, 4, 5)


class TestTraceFormatRegistry:
    def test_unknown_kind_raises(self, tmp_path: Path):
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1}\n',
        )
        source = FileDataArgs(kind="json_file", path=trace)
        config = TraceDataArgs(kind="unknown_kind", source=source)
        dataset = DatasetDeserializerFactory.deserialize(
            config=source,
            processor_factory=mock_processor,
            random_seed=42,
        )
        with pytest.raises(DataNotSupportedError, match="not registered"):
            TraceFormatRegistry.dispatch(config, dataset)


class TestTraceDataArgsSessionDuration:
    @pytest.mark.smoke
    def test_accepts_wait_caps_and_time_scale(self, tmp_path: Path):
        """Wait caps and time_scale are valid format-agnostic trace data arguments.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        args = MinimalTraceFormatArgs(
            source=trace_file_source(path),
            max_wait=30.0,
            max_session_wait=60.0,
            min_concurrent_sessions=8,
            max_concurrent_sessions=16,
            time_scale=2.0,
        )
        assert args.max_wait == 30.0
        assert args.max_session_wait == 60.0
        assert args.min_concurrent_sessions == 8
        assert args.max_concurrent_sessions == 16
        assert args.time_scale == 2.0

    @pytest.mark.smoke
    def test_defaults_leave_faithful_replay(self, tmp_path: Path):
        """Unset wait caps and default time_scale leave timestamps unchanged.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        args = MinimalTraceFormatArgs(source=trace_file_source(path))
        assert args.max_wait is None
        assert args.max_session_wait is None
        assert args.min_concurrent_sessions is None
        assert args.max_concurrent_sessions is None
        assert args.time_scale == 1.0
        assert args.copies == 1
        assert args.copy_offset == 1.0

    @pytest.mark.smoke
    def test_accepts_copies(self, tmp_path: Path):
        """copies is a valid format-agnostic trace data argument.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        args = MinimalTraceFormatArgs(source=trace_file_source(path), copies=3)
        assert args.copies == 3

    @pytest.mark.smoke
    def test_rejects_copies_below_one(self, tmp_path: Path):
        """copies must be at least 1.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        with pytest.raises(ValidationError):
            MinimalTraceFormatArgs(source=trace_file_source(path), copies=0)

    @pytest.mark.smoke
    def test_accepts_copy_offset(self, tmp_path: Path):
        """copy_offset is a valid format-agnostic trace data argument.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        args = MinimalTraceFormatArgs(source=trace_file_source(path), copy_offset=0.5)
        assert args.copy_offset == 0.5

    @pytest.mark.smoke
    def test_rejects_copy_offset_below_zero(self, tmp_path: Path):
        """copy_offset must be at least 0.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        with pytest.raises(ValidationError):
            MinimalTraceFormatArgs(source=trace_file_source(path), copy_offset=-0.1)

    @pytest.mark.smoke
    def test_rejects_max_concurrent_sessions_below_one(self, tmp_path: Path):
        """max_concurrent_sessions must be at least 1.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        with pytest.raises(ValidationError):
            MinimalTraceFormatArgs(
                source=trace_file_source(path), max_concurrent_sessions=0
            )

    @pytest.mark.smoke
    def test_rejects_min_greater_than_max_concurrent_sessions(self, tmp_path: Path):
        """min_concurrent_sessions cannot exceed max_concurrent_sessions.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        with pytest.raises(ValidationError):
            MinimalTraceFormatArgs(
                source=trace_file_source(path),
                min_concurrent_sessions=4,
                max_concurrent_sessions=2,
            )

    @pytest.mark.smoke
    def test_accepts_min_less_than_or_equal_max_concurrent_sessions(
        self, tmp_path: Path
    ):
        """min and max concurrent bounds may be set together when min <= max.

        ## WRITTEN BY AI ##
        """
        path = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 1, "output_length": 1}\n',
        )
        args = MinimalTraceFormatArgs(
            source=trace_file_source(path),
            min_concurrent_sessions=2,
            max_concurrent_sessions=4,
        )
        assert args.min_concurrent_sessions == 2
        assert args.max_concurrent_sessions == 4


@dataclasses.dataclass
class TraceColumnGenerator:
    name: str
    # Function with row index as the one argument
    data_generator: Callable[[int], Any]


def write_trace(tmp_path: Path, content: str, suffix: str = ".jsonl") -> Path:
    path = tmp_path / f"trace{suffix}"
    path.write_text(content)
    return path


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


def load_graph(row: dict) -> ConversationGraphData:
    return ConversationGraphData.model_validate(json.loads(row["conversation_turns"]))


def load_graph_turns(row: dict) -> list[ConversationTurnData]:
    return load_graph(row).turns


def get_from_kwargs(keys, kwargs) -> dict:
    return {k: v for k, v in kwargs.items() if k in keys}


class TestTraceDatasetDeserializer:
    @pytest.fixture
    def deserializer(self) -> TraceDatasetDeserializer:
        return TraceDatasetDeserializer()

    def deserialize(self, deserializer, data, **kwargs):
        col_kwargs = get_from_kwargs(
            (
                "timestamp_column",
                "prompt_tokens_column",
                "output_tokens_column",
                "max_wait",
                "max_session_wait",
                "min_concurrent_sessions",
                "max_concurrent_sessions",
                "time_scale",
                "calculate_requeue_delay",
                "copies",
                "copy_offset",
            ),
            kwargs,
        )
        config = MinimalTraceFormatArgs(source=trace_file_source(data), **col_kwargs)
        return deserializer(
            config=config,
            processor_factory=mock_processor,
            random_seed=42,
        )

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        "suffix",
        [".json", ".jsonl"],
    )
    def test_loads_json(self, tmp_path: Path, deserializer, suffix):
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 2, "input_length": 20, "output_length": 2}\n',
            suffix=suffix,
        )
        ds = self.deserialize(deserializer, trace)
        conv = [turn for row in ds for turn in load_graph_turns(row)]
        for i, turn in enumerate(conv):
            assert turn.columns["relative_timestamp_column"][0] == i
            assert turn.columns["prompt_tokens_count_column"][0] == (i + 1) * 10
            assert turn.columns["output_tokens_count_column"][0] == i + 1

    @pytest.mark.sanity
    def test_loads_csv(self, tmp_path: Path, deserializer):
        trace = write_trace(
            tmp_path,
            "timestamp,input_length,output_length\n1,10,1\n2,20,2\n",
            suffix=".csv",
        )
        ds = self.deserialize(deserializer, trace)
        conv = [turn for row in ds for turn in load_graph_turns(row)]
        for i, turn in enumerate(conv):
            assert turn.columns["relative_timestamp_column"][0] == i
            assert turn.columns["prompt_tokens_count_column"][0] == (i + 1) * 10
            assert turn.columns["output_tokens_count_column"][0] == i + 1

    @pytest.mark.smoke
    def test_loads_sorted_rows_and_keeps_token_columns_aligned(
        self, tmp_path: Path, deserializer
    ):
        n_rows = 10
        trace = write_trace(
            tmp_path,
            generate_trace(
                n_rows,
                [
                    TraceColumnGenerator("timestamp", lambda i: n_rows - i),
                    TraceColumnGenerator("input_length", lambda i: n_rows - i),
                    TraceColumnGenerator("output_length", lambda i: (n_rows - i) * 10),
                ],
            ),
        )
        ds = self.deserialize(deserializer, trace)
        assert isinstance(ds, IterableDataset)
        conversations = [load_graph(row) for row in ds]
        proc = mock_processor()
        assert len(conversations) == n_rows
        for i, conversation in enumerate(conversations):
            assert len(conversation.turns) == 1
            turn = conversation.turns[0]
            assert turn.node_id == "main_0"
            assert not turn.parents
            n_in = turn.columns["prompt_tokens_count_column"][0]
            assert n_in == i + 1
            assert turn.columns["output_tokens_count_column"][0] == (i + 1) * 10
            assert len(proc.encode(turn.columns["text_column"][0])) == n_in

    @pytest.mark.smoke
    def test_emits_relative_timestamp_column_column_sorted_from_trace(
        self, tmp_path: Path, deserializer
    ):
        n_rows = 5
        trace = write_trace(
            tmp_path,
            generate_trace(
                n_rows,
                [
                    TraceColumnGenerator("timestamp", lambda i: i + 3),
                    TraceColumnGenerator("input_length", lambda i: i),
                    TraceColumnGenerator("output_length", lambda i: i),
                ],
            ),
        )
        ds = self.deserialize(deserializer, trace)
        conv = [turn for row in ds for turn in load_graph_turns(row)]
        for i, turn in enumerate(conv):
            assert turn.columns["relative_timestamp_column"][0] == i

    @pytest.mark.smoke
    def test_max_session_wait_rewrites_emitted_timestamps(
        self, tmp_path: Path, deserializer
    ):
        """max_session_wait compresses gaps between independent trace rows.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 1450, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, max_session_wait=30.0)
        conv = [turn for row in ds for turn in load_graph_turns(row)]
        timestamps = [turn.columns["relative_timestamp_column"][0] for turn in conv]
        assert timestamps == pytest.approx([0.0, 10.0, 40.0])

    @pytest.mark.smoke
    def test_time_scale_applied_after_wait_caps(self, tmp_path: Path, deserializer):
        """Wait caps run in original seconds; time_scale multiplies the result.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 1450, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(
            deserializer, trace, max_session_wait=30.0, time_scale=2.0
        )
        conv = [turn for row in ds for turn in load_graph_turns(row)]
        timestamps = [turn.columns["relative_timestamp_column"][0] for turn in conv]
        assert timestamps == pytest.approx([0.0, 20.0, 80.0])

    @pytest.mark.smoke
    def test_copies_replays_full_dataset_sequentially(
        self, tmp_path: Path, deserializer
    ):
        """copies=N emits N full passes of the original conversations.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 20, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=3)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx(
            [0.0, 10.0, 20.0, 20.0, 30.0, 40.0, 40.0, 50.0, 60.0]
        )

    @pytest.mark.smoke
    def test_copies_next_pass_starts_at_previous_last_timestamp(
        self, tmp_path: Path, deserializer
    ):
        """Pass k+1's first request is scheduled at pass k's last timestamp.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 5, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 15, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=2)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps[:2] == pytest.approx([0.0, 10.0])
        assert timestamps[2] == pytest.approx(timestamps[1])
        assert timestamps[2:] == pytest.approx([10.0, 20.0])

    @pytest.mark.sanity
    def test_copies_preserve_packed_shape_across_passes(
        self, tmp_path: Path, deserializer
    ):
        """Each copies pass is packed independently, then shifted by the previous end.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 1450, "input_length": 10, "output_length": 1}\n',
        )
        packed = self.deserialize(deserializer, trace, max_session_wait=30.0)
        packed_ts = [
            turn.columns["relative_timestamp_column"][0]
            for row in packed
            for turn in load_graph_turns(row)
        ]
        copied = self.deserialize(deserializer, trace, max_session_wait=30.0, copies=2)
        copied_ts = [
            turn.columns["relative_timestamp_column"][0]
            for row in copied
            for turn in load_graph_turns(row)
        ]
        assert packed_ts == pytest.approx([0.0, 10.0, 40.0])
        offset = packed_ts[-1]
        assert copied_ts[:3] == pytest.approx(packed_ts)
        assert copied_ts[3:] == pytest.approx([ts + offset for ts in packed_ts])

    @pytest.mark.regression
    def test_copies_stay_sequential_when_min_concurrent_sessions_set(
        self, tmp_path: Path, deserializer
    ):
        """Packing must not overlay copies or collapse single-turn arrivals to t=0.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 20, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=4, min_concurrent_sessions=4)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        inner = [0.0, 10.0, 20.0]
        expected = []
        offset = 0.0
        for _ in range(4):
            expected.extend(ts + offset for ts in inner)
            offset += inner[-1]
        assert timestamps == pytest.approx(expected)

    @pytest.mark.regression
    def test_wait_capped_single_turn_keeps_spacing_across_copies(
        self, tmp_path: Path, deserializer
    ):
        """max_session_wait spacing survives min_concurrent_sessions and copies.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 0.5, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.5, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 61.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 65.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 70.0, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(
            deserializer,
            trace,
            copies=4,
            min_concurrent_sessions=4,
            max_session_wait=1.0,
        )
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        inner = [0.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        expected = []
        offset = 0.0
        for _ in range(4):
            expected.extend(ts + offset for ts in inner)
            offset += inner[-1]
        assert timestamps == pytest.approx(expected)

    @pytest.mark.smoke
    def test_min_concurrent_sessions_does_not_collapse_single_turn_rows(
        self, tmp_path: Path, deserializer
    ):
        """Inner packing leaves single-request arrivals in place.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 0.5, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.5, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, min_concurrent_sessions=4)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx([0.0, 0.5, 60.0, 60.5])

    @pytest.mark.smoke
    def test_copy_offset_zero_overlays_inner_timestamps(
        self, tmp_path: Path, deserializer
    ):
        """copy_offset=0 starts each copy at the prior copy's first timestamp.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 20, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=3, copy_offset=0.0)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        inner = [0.0, 10.0, 20.0]
        assert timestamps == pytest.approx(inner * 3)

    @pytest.mark.sanity
    def test_copy_offset_half_starts_at_prior_midpoint(
        self, tmp_path: Path, deserializer
    ):
        """copy_offset=0.5 starts the next copy halfway through the prior span.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 20, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=2, copy_offset=0.5)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx([0.0, 10.0, 20.0, 10.0, 20.0, 30.0])

    @pytest.mark.sanity
    def test_copy_offset_above_one_adds_gap(self, tmp_path: Path, deserializer):
        """copy_offset>1 inserts a gap after the prior copy ends.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 10, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 20, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(deserializer, trace, copies=2, copy_offset=1.5)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])

    @pytest.mark.regression
    def test_copy_offset_gap_not_clamped_by_max_session_wait(
        self, tmp_path: Path, deserializer
    ):
        """Wait caps stay per copy, so copy_offset gaps are not shortened.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 100, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(
            deserializer,
            trace,
            copies=2,
            copy_offset=3.0,
            max_session_wait=1.0,
        )
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx([0.0, 1.0, 3.0, 4.0])

    @pytest.mark.smoke
    def test_copy_offset_zero_does_not_collapse_single_turn_rows(
        self, tmp_path: Path, deserializer
    ):
        """Packing after overlay still leaves single-request arrivals in place.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 0.5, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.0, "input_length": 10, "output_length": 1}\n'
            '{"timestamp": 60.5, "input_length": 10, "output_length": 1}\n',
        )
        ds = self.deserialize(
            deserializer,
            trace,
            copies=2,
            copy_offset=0.0,
            min_concurrent_sessions=4,
        )
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        inner = [0.0, 0.5, 60.0, 60.5]
        assert timestamps == pytest.approx(inner * 2)

    @pytest.mark.regression
    def test_accepts_columns_beyond_the_required_ones(
        self, tmp_path: Path, deserializer
    ):
        """Extra trace columns are ignored rather than rejected.

        Real trace files carry per-request metadata (model, type, timings) that
        the deserializer does not consume.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1, '
            '"model": "a", "type": "s", "api_time": 4.87}\n'
            '{"timestamp": 2, "input_length": 20, "output_length": 2, '
            '"model": "a", "type": "n", "api_time": 2.87}\n',
        )
        ds = self.deserialize(deserializer, trace)
        turns = [turn for row in ds for turn in load_graph_turns(row)]
        assert len(turns) == 2
        for i, turn in enumerate(turns):
            assert turn.columns["prompt_tokens_count_column"][0] == (i + 1) * 10
            assert turn.columns["output_tokens_count_column"][0] == i + 1

    @pytest.mark.regression
    def test_accepts_missing_values_outside_the_required_columns(
        self, tmp_path: Path, deserializer
    ):
        """Nulls outside the required columns do not fail validation.

        Covers both shapes real traces produce: a column absent from some
        records, and a column that is null on every record.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1, '
            '"ttft": 0.4, "stop": null}\n'
            '{"timestamp": 2, "input_length": 20, "output_length": 2, "stop": null}\n',
        )
        ds = self.deserialize(deserializer, trace)
        turns = [turn for row in ds for turn in load_graph_turns(row)]
        assert len(turns) == 2

    @pytest.mark.smoke
    def test_rejects_invalid_path(self, deserializer):
        with pytest.raises(ValidationError, match="not a valid path"):
            MinimalTraceFormatArgs(
                source=FileDataArgs(kind="json_file", path=123),
            )
        with pytest.raises(
            DataNotSupportedError,
            match=r"expected str or Path to a local \.json or \.jsonl file",
        ):
            self.deserialize(deserializer, "bad_path.jsonl")
        with pytest.raises(
            DataNotSupportedError,
            match=r"expected str or Path to a local \.json or \.jsonl file",
        ):
            self.deserialize(deserializer, Path.cwd())

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("content", "kwargs", "match", "error_type"),
        [
            (
                '{"ts": 0, "input_length": 10, "output_length": 5}\n',
                {},
                "timestamp",
                DataNotSupportedError,
            ),
            (
                '{"timestamp": 0, "input_length": 10}\n',
                {},
                "output_length",
                DataNotSupportedError,
            ),
            (
                '{"timestamp": 0, "prompt_tokens": 10, "output_length": 5}\n',
                {
                    "prompt_tokens_column": "prompt_tokens",
                    "output_tokens_column": "out",
                },
                "out",
                DataNotSupportedError,
            ),
        ],
    )
    def test_trace_validation_raises(
        self, tmp_path: Path, deserializer, content, kwargs, match, error_type
    ):
        trace = write_trace(tmp_path, content)
        with pytest.raises(error_type, match=match):
            self.deserialize(deserializer, trace, **kwargs)

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("content", "kwargs", "match"),
        [
            (
                '{"timestamp": 0, "input_length": -1, "output_length": 5}\n',
                {},
                "non-negative",
            ),
            (
                '{"timestamp": 0, "input_length": 10, "output_length": -1}\n',
                {},
                "non-negative",
            ),
        ],
    )
    def test_trace_row_validation_raises(
        self, tmp_path: Path, deserializer, content, kwargs, match
    ):
        """Row-level validation runs during iteration, not at deserialize.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(tmp_path, content)
        ds = self.deserialize(deserializer, trace, **kwargs)
        with pytest.raises(InvalidRowError, match=match):
            next(iter(ds))

    @pytest.mark.sanity
    def test_unsupported_file_suffix_raises(self, tmp_path: Path, deserializer):
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0, "input_length": 10, "output_length": 5, '
            '"hash_ids": [0]}\n',
            suffix=".txt",
        )
        with pytest.raises(
            DataNotSupportedError,
            match=r"expected str or Path to a local \.json or \.jsonl file",
        ):
            self.deserialize(deserializer, trace)

    @pytest.mark.sanity
    def test_missing_duration_column_warns_once(self, tmp_path: Path, deserializer):
        """
        A trace without a duration column logs one warning at load.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1}\n',
        )
        with patch("guidellm.data.deserializers.trace_common.logger") as mock_logger:
            self.deserialize(deserializer, trace)

        assert mock_logger.warning.call_count == 1

    @pytest.mark.sanity
    def test_present_duration_column_does_not_warn(self, tmp_path: Path, deserializer):
        """
        A trace that includes the duration column does not warn.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1, '
            '"duration": 0.5}\n',
        )
        with patch("guidellm.data.deserializers.trace_common.logger") as mock_logger:
            self.deserialize(deserializer, trace)

        mock_logger.warning.assert_not_called()

    @pytest.mark.sanity
    def test_missing_duration_warns_about_packing(self, tmp_path: Path, deserializer):
        """The missing-duration warning explains that packing cannot cap rows.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1}\n',
        )
        with patch("guidellm.data.deserializers.trace_common.logger") as mock_logger:
            self.deserialize(deserializer, trace, max_concurrent_sessions=4)

        assert mock_logger.warning.call_count == 1
        args = mock_logger.warning.call_args.args
        message = str(args[0]) + "".join(str(arg) for arg in args[1:])
        assert "max_concurrent_sessions" in message

    @pytest.mark.sanity
    def test_max_concurrent_sessions_rewrites_emitted_timestamps(
        self, tmp_path: Path, deserializer
    ):
        """max_concurrent_sessions delays rows that would overlap.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1, '
            '"duration": 10.0}\n'
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1, '
            '"duration": 10.0}\n'
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1, '
            '"duration": 10.0}\n'
            '{"timestamp": 0.0, "input_length": 10, "output_length": 1, '
            '"duration": 10.0}\n',
        )
        ds = self.deserialize(deserializer, trace, max_concurrent_sessions=2)
        timestamps = [
            turn.columns["relative_timestamp_column"][0]
            for row in ds
            for turn in load_graph_turns(row)
        ]
        assert timestamps == pytest.approx([0.0, 0.0, 10.0, 10.0])

    @pytest.mark.sanity
    def test_negative_duration_column_raises(self, tmp_path: Path, deserializer):
        """A negative recorded duration is rejected during row validation.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 1, "input_length": 10, "output_length": 1, '
            '"duration": -0.5}\n',
        )
        ds = self.deserialize(deserializer, trace)
        with pytest.raises(InvalidRowError, match="non-negative"):
            next(iter(ds))


class TestTraceDurationColumn:
    """Recorded request duration reaches scheduling settings.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    def test_duration_scales_onto_request_settings(self, tmp_path: Path):
        """
        A duration column is stored on RequestSettings after dataset time_scale.

        ## WRITTEN BY AI ##
        """
        source = trace_file_source(write_trace(tmp_path, ""))
        config = MinimalTraceFormatArgs(
            kind="trace_synthetic",
            source=source,
            time_scale=2.0,
        )
        dataset = Dataset.from_dict(
            {
                "timestamp": [10.0, 15.0],
                "input_length": [4, 4],
                "output_length": [1, 1],
                "duration": [1.0, 0.5],
            }
        )
        trace_format = MinimalTraceFormat(config, dataset)
        graph = TraceFormatBase.build_conversation_graph(
            trace_format,
            dataset,
            mock_processor(),
            Faker(),
        )
        TraceSessionTiming(time_scale=config.time_scale).apply_scale(graph)

        finalized = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())(
            [{"conversation_turns_column": [graph.model_dump(mode="json")]}]
        )

        assert isinstance(finalized, GenerativeConversationGraph)
        assert finalized.nodes["main_0"].settings.trace_duration == pytest.approx(2.0)
        assert finalized.nodes["main_1"].settings.trace_duration == pytest.approx(1.0)
        assert finalized.nodes["main_0"].settings.relative_timestamp == pytest.approx(
            0.0
        )
        assert finalized.nodes["main_1"].settings.relative_timestamp == pytest.approx(
            10.0
        )


class TestTraceDerivedRequeueDelay:
    """Trace timing derives per-turn think time by default.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_option_defaults_true(self, tmp_path: Path):
        """The derived-delay option is enabled by default.

        ## WRITTEN BY AI ##
        """
        source = trace_file_source(write_trace(tmp_path, ""))
        config = MinimalTraceFormatArgs(kind="trace_synthetic", source=source)
        assert config.calculate_requeue_delay is True
        assert (
            MinimalTraceFormatArgs(
                kind="trace_synthetic",
                source=source,
                calculate_requeue_delay=False,
            ).calculate_requeue_delay
            is False
        )

    @pytest.mark.sanity
    def test_derived_delay_scales_and_lifts_to_settings(self, tmp_path: Path):
        """The derived gap uses scaled timestamps and reaches RequestSettings.

        ## WRITTEN BY AI ##
        """
        source = trace_file_source(write_trace(tmp_path, ""))
        config = MinimalTraceFormatArgs(
            kind="trace_synthetic",
            source=source,
            time_scale=2.0,
        )
        dataset = Dataset.from_dict(
            {
                "timestamp": [10.0, 15.0],
                "input_length": [4, 4],
                "output_length": [1, 1],
                "duration": [1.0, 0.5],
            }
        )
        trace_format = MinimalTraceFormat(config, dataset)
        graph = TraceFormatBase.build_conversation_graph(
            trace_format,
            dataset,
            mock_processor(),
            Faker(),
        )
        TraceSessionTiming(time_scale=config.time_scale).apply_scale(graph)
        derive_requeue_delays(graph)

        finalized = GenerativeRequestFinalizer(GenerativeRequestFinalizerArgs())(
            [{"conversation_turns_column": [graph.model_dump(mode="json")]}]
        )

        assert isinstance(finalized, GenerativeConversationGraph)
        # parent runs 0..2 after scaling, child starts at 10
        assert finalized.nodes["main_0"].settings.requeue_delay == pytest.approx(8.0)
        assert finalized.nodes["main_1"].settings.requeue_delay is None

    @pytest.mark.sanity
    def test_single_turn_trace_has_no_derived_delay(self, tmp_path: Path):
        """Independent single-turn rows have no parent to gate.

        ## WRITTEN BY AI ##
        """
        trace = write_trace(
            tmp_path,
            '{"timestamp": 0.0, "input_length": 4, "output_length": 1, '
            '"duration": 1.0}\n'
            '{"timestamp": 5.0, "input_length": 4, "output_length": 1, '
            '"duration": 1.0}\n',
        )
        deserializer = TraceDatasetDeserializer()
        dataset = deserializer(
            config=MinimalTraceFormatArgs(source=trace_file_source(trace)),
            processor_factory=mock_processor,
            random_seed=42,
        )

        turns = [turn for row in dataset for turn in load_graph_turns(row)]

        assert turns
        assert all("requeue_delay_column" not in turn.columns for turn in turns)


def concat_processor() -> Mock:
    """Tokenizer whose decode concatenates per-token pieces with no separator.

    For such a tokenizer ``decode(a + b) == decode(a) + decode(b)``, so the
    per-block decoded-text cache produces byte-identical prompts to decoding the
    full token list (the invariant real byte-level BPE tokenizers also satisfy).
    """
    proc = Mock()
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: "".join(
        f"<{t}>" for t in tokens
    )
    return proc


@pytest.mark.smoke
def test_create_prompt_from_hash_ids_uncached_decodes_full_list():
    """Without a text cache, the full concatenated token list is decoded once.

    ## WRITTEN BY AI ##
    """
    proc = concat_processor()
    table = {1: (10, 11), 2: (20,), 3: (30, 31)}
    result = create_prompt_from_hash_ids([1, 2, 3], table, proc)
    assert result == "<10><11><20><30><31>"
    proc.decode.assert_called_once_with([10, 11, 20, 30, 31], skip_special_tokens=True)


@pytest.mark.sanity
def test_create_prompt_from_hash_ids_cached_matches_uncached():
    """The cached path yields the same prompt as the uncached full-list decode.

    ## WRITTEN BY AI ##
    """
    table = {1: (10, 11), 2: (20,), 3: (30, 31), 4: (40,)}
    requests = [[1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 4]]
    cache: dict[int, str] = {}
    for ids in requests:
        uncached = create_prompt_from_hash_ids(ids, table, concat_processor())
        cached = create_prompt_from_hash_ids(ids, table, concat_processor(), cache)
        assert cached == uncached


@pytest.mark.sanity
def test_create_prompt_from_hash_ids_cache_decodes_each_block_once():
    """Each unique block is decoded at most once; reused blocks hit the cache.

    ## WRITTEN BY AI ##
    """
    proc = concat_processor()
    table = {1: (10,), 2: (20,), 3: (30,)}
    cache: dict[int, str] = {}
    create_prompt_from_hash_ids([1, 2], table, proc, cache)
    create_prompt_from_hash_ids([1, 2, 3], table, proc, cache)
    create_prompt_from_hash_ids([1, 2, 3], table, proc, cache)
    # 6 blocks referenced across requests, but only 3 distinct -> 3 decodes.
    assert proc.decode.call_count == 3
    assert set(cache) == {1, 2, 3}


@pytest.mark.sanity
def test_tokenizer_supports_block_concat_true_for_concatenating_decode():
    """A byte-level-BPE-like tokenizer (self-delimiting, no separator) probes True.

    ## WRITTEN BY AI ##
    """
    proc = Mock()
    proc.encode.side_effect = lambda text: list(range(len(text.split())))
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: "".join(
        f"<{t}>" for t in tokens
    )
    assert tokenizer_supports_block_concat(proc) is True


@pytest.mark.sanity
def test_tokenizer_supports_block_concat_false_for_space_joining_decode():
    """A tokenizer that re-inserts separators at boundaries probes False.

    ## WRITTEN BY AI ##
    """
    proc = Mock()
    proc.encode.side_effect = lambda text: list(range(len(text.split())))
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: " ".join(
        f"tok{i}" for i, _ in enumerate(tokens)
    )
    assert tokenizer_supports_block_concat(proc) is False


@pytest.mark.smoke
def test_tokenizer_supports_block_concat_false_when_too_few_tokens():
    """A probe that yields fewer than two tokens cannot be verified, so it is False.

    ## WRITTEN BY AI ##
    """
    proc = Mock()
    proc.encode.side_effect = lambda text: [0]
    proc.decode.side_effect = lambda tokens, skip_special_tokens=False: ""
    assert tokenizer_supports_block_concat(proc) is False
