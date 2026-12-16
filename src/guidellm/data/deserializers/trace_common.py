"""Trace file deserializer that generates synthetic prompts per row.

Reads a trace file (consisting of at least the columns timestamp, input_length,
output_length) and yields one row per line with a synthetic prompt matching the
requested input_length for replay benchmarks."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

import numpy as np
from datasets import (
    Dataset,
    DatasetInfo,
    Features,
    IterableDataset,
    Value,
)
from datasets.iterable_dataset import _BaseExamplesIterable
from faker import Faker
from transformers import PreTrainedTokenizerBase

from guidellm.data.deserializers.deserializer import (
    DataNotSupportedError,
    DatasetDeserializer,
    DatasetDeserializerFactory,
)
from guidellm.data.deserializers.trace_session_timing import (
    TraceSessionTiming,
    derive_requeue_delays,
    graph_max_timestamp,
    graph_min_timestamp,
    shift_graph_timestamps,
)
from guidellm.data.schemas import InvalidRowError
from guidellm.data.schemas.conversation_graph_data import (
    ConversationGraphData,
    ConversationParentRef,
    ConversationTurnData,
)
from guidellm.logger import logger
from guidellm.schemas.data.deserializers import TraceDataArgs
from guidellm.utils.imports import json
from guidellm.utils.registry import RegistryMixin

__all__ = [
    "TraceDatasetDeserializer",
    "TraceFormatBase",
    "TraceFormatRegistry",
    "create_distinct_token_block",
    "create_prompt_from_hash_ids",
    "decode_prompt",
    "duration_columns",
    "fill_hash_id_table",
    "generate_token_ids",
    "get_missing_columns",
    "tokenizer_supports_block_concat",
]


def decode_prompt(
    processor: PreTrainedTokenizerBase,
    token_ids: list[int],
) -> str:
    """Decode token ids into a prompt string."""
    decoded = processor.decode(token_ids, skip_special_tokens=True)
    if isinstance(decoded, list):
        return decoded[0] if decoded else ""
    return decoded


def generate_token_ids(
    token_count: int,
    processor: PreTrainedTokenizerBase,
    faker: Faker,
    margin_of_safety: int = 8,
) -> tuple[int, ...]:
    """Generate `token_count` synthetic token ids for trace prompt construction.

    Ideally, `margin_of_safety` should be set to slighty more than
    the average number of characters used by tokenizers to form one token."""
    attempt = 0
    while True:
        attempt += 1
        # The Faker.text() can only generate text of at least 5 characters.
        num_chars = max(token_count * margin_of_safety * attempt, 5)
        text = faker.text(num_chars)
        # Without special tokens: a BOS id kept here would be dropped when
        # the prompt is decoded, leaving each block one token short.
        token_ids = processor.encode(text, add_special_tokens=False)
        if len(token_ids) >= token_count:
            return tuple(token_ids[:token_count])


def get_missing_columns(
    required_columns: list[str], actual_columns: list[str]
) -> list[str]:
    return [c for c in required_columns if c not in actual_columns]


def duration_columns(row: dict, config: TraceDataArgs) -> dict[str, list[float]]:
    """Map an optional duration column onto request scheduling columns.

    :param row: Trace row that may contain ``config.duration_column``.
    :param config: Trace format arguments naming that column.
    :return: ``{"request_duration_column": [seconds]}`` when the column is
        present and non-null, otherwise an empty dict.
    """
    column = config.duration_column
    if column not in row or row[column] is None:
        return {}
    return {"request_duration_column": [float(row[column])]}


def create_prompt_from_hash_ids(
    hash_ids: list[int],
    hash_id_table: dict[int, tuple[int, ...]],
    processor: PreTrainedTokenizerBase,
    hash_id_text: dict[int, str] | None = None,
) -> str:
    """Returns a synthetic prompt from `hash_ids` using pre-generated token blocks.

    When ``hash_id_text`` is provided, each block is decoded to text at most once
    (cached by hash ID) and the prompt is composed by concatenating the cached
    block strings. This avoids re-decoding the full token list on every request,
    which dominates DAG construction on multi-turn traces with heavy prefix reuse.
    When ``hash_id_text`` is ``None`` the full concatenated token list is decoded
    in a single call (the original, byte-exact behavior).

    Precondition: All ids in ``hash_ids`` appear in ``hash_id_table``.

    :param hash_ids: Ordered hash IDs for one prompt.
    :param hash_id_table: Token blocks keyed by hash ID.
    :param processor: Tokenizer used to decode token blocks to text.
    :param hash_id_text: Optional decoded-text cache keyed by hash ID, with the
        same lifetime/scope as ``hash_id_table``. When given, enables per-block
        decode caching; when ``None``, the full token list is decoded at once.
    :return: The composed prompt string.
    """
    if hash_id_text is None:
        prompt_token_ids = [
            token for hash_id in hash_ids for token in hash_id_table[hash_id]
        ]
        return decode_prompt(processor, prompt_token_ids)

    parts: list[str] = []
    for hash_id in hash_ids:
        text = hash_id_text.get(hash_id)
        if text is None:
            text = decode_prompt(processor, list(hash_id_table[hash_id]))
            hash_id_text[hash_id] = text
        parts.append(text)
    return "".join(parts)


def tokenizer_supports_block_concat(processor: PreTrainedTokenizerBase) -> bool:
    """Returns True if composing a prompt from separately decoded token blocks is
    byte-identical to decoding the full token list at once.

    The decoded-block cache composes each prompt by concatenating the decoded text
    of individual hash-id blocks. That is exact only when
    ``decode(a) + decode(b) == decode(a + b)`` holds for the tokenizer, which is the
    case for byte-level BPE tokenizers (e.g. Qwen, Llama 3, GPT-2) but not for
    tokenizers that normalize or insert separators at token boundaries (e.g.
    SentencePiece). Callers reuse decoded blocks only when this returns True and
    otherwise decode the full token list per request, so prompts stay byte-exact for
    every tokenizer. Probed with ASCII text (every token boundary is single-byte) so
    the result reflects the tokenizer's concatenation behavior, not UTF-8 splitting.

    :param processor: Tokenizer to probe.
    :return: True if per-block decode composition is byte-identical to full-list
        decoding.
    """
    probe = (
        "The quick brown fox jumps over the lazy dog. "
        "Pack my box with five dozen liquor jugs 1234567890."
    )
    token_ids = list(processor.encode(probe))
    full = decode_prompt(processor, token_ids)
    tested_any_boundary = False
    for split in range(1, len(token_ids)):
        tested_any_boundary = True
        first = decode_prompt(processor, token_ids[:split])
        second = decode_prompt(processor, token_ids[split:])
        if first + second != full:
            return False
    # With fewer than two tokens there is no boundary to verify; treat as unsafe.
    return tested_any_boundary


def create_distinct_token_block(
    block_size: int,
    sibling_token_blocks: set[tuple[int, ...]],
    processor: PreTrainedTokenizerBase,
    faker: Faker,
    max_attempts: int = 20,
) -> tuple[int, ...]:
    """Constructs a new token block of `block_size` that does not appear in
    `sibling_token_blocks`."""
    attempt = 0
    while attempt < max_attempts:
        token_ids = generate_token_ids(block_size, processor, faker)
        if token_ids not in sibling_token_blocks:
            return token_ids
        attempt += 1
    raise ValueError(
        f"Failed to generate distinct synthetic token block after {attempt} attempts"
    )


def fill_hash_id_table(
    ids: Sequence[int],
    hash_id_table: dict[int, tuple[int, ...]],
    sibling_token_blocks: dict[Any, set[tuple[int, ...]]],
    processor: PreTrainedTokenizerBase,
    faker: Faker,
    tokens_for_hash_id: Callable[[int, int], int],
) -> None:
    """Ensure each id has a distinct sibling-aware token block in ``hash_id_table``.

    Unseen hash IDs are allocated with :func:`create_distinct_token_block` so
    siblings under the same previous id receive different token blocks.
    Existing entries are left unchanged.

    :param ids: Ordered hash IDs for one prompt.
    :param hash_id_table: Mapping of hash ID to token block. Mutated in place.
    :param sibling_token_blocks: Token blocks already used per previous hash ID.
        Mutated in place.
    :param processor: Tokenizer used to generate synthetic token blocks.
    :param faker: Random text source for synthetic tokens.
    :param tokens_for_hash_id: ``(idx, hash_id) -> block size`` for unseen IDs.
    """
    for idx, hash_id in enumerate(ids):
        if hash_id not in hash_id_table:
            prev_id = None if idx == 0 else ids[idx - 1]
            sibling_token_blocks.setdefault(prev_id, set())
            block = create_distinct_token_block(
                tokens_for_hash_id(idx, hash_id),
                sibling_token_blocks[prev_id],
                processor,
                faker,
            )
            hash_id_table[hash_id] = block
            sibling_token_blocks[prev_id].add(block)


def _seeded_faker(random_seed: int, copy_index: int) -> Faker:
    """Build a Faker instance for sequential dataset copy ``copy_index``."""
    faker = Faker()
    faker.seed_instance(random_seed + copy_index * 1_000_003)
    return faker


class TraceFormatBase(Protocol):
    config: TraceDataArgs
    dataset: Dataset

    def __init__(self, config, dataset: Dataset) -> None: ...

    def has_duration_column(self) -> bool:
        """
        Return whether this trace includes the configured duration column.

        The default checks top-level dataset columns. Nested formats override
        this to look at the row shape they actually read. Called once at load.

        :return: True when ``config.duration_column`` is present
        """
        return self.config.duration_column in self.dataset.column_names

    def __iter__(self) -> Iterable[Dataset]:
        """Returns the next conversation as a `Dataset`."""

    def reset(self) -> None:
        pass

    def reset_hash_tables(self) -> None: ...

    def required_columns(self) -> Features: ...

    def find_required_columns(self, columns: list[str]) -> list[str]:
        """Checks if all required columns needed by the format exist
        and are located in the expected place."""

    def validate_row(self, row: dict) -> None:
        """Called during iteration via ``_validate_api_row``."""

    def create_prompt(
        self, row: dict, processor: PreTrainedTokenizerBase, faker: Faker
    ) -> str:
        """Called within `trace_common.TraceExamplesIterable` on each iteration.
        Returns a generated synthetic prompt."""

    def build_conversation_graph(
        self,
        conversation: Dataset,
        processor: PreTrainedTokenizerBase,
        faker: Faker,
    ) -> ConversationGraphData:
        """Build a conversation graph from one ``__iter__`` conversation.

        The default emits a linear ``main_*`` chain. Formats with branches
        or subagents should override this rather than branching in the
        shared iterable.
        """
        start_ts = conversation[0][self.config.timestamp_column]
        turns = []
        for turn_idx, turn in enumerate(conversation):
            parents = []
            if turn_idx > 0:
                parents.append(
                    ConversationParentRef(parent_node_id=f"main_{turn_idx - 1}")
                )

            _validate_api_row(turn, self.config, self.validate_row)
            prompt = self.create_prompt(turn, processor, faker)
            relative_timestamp = turn[self.config.timestamp_column] - start_ts
            columns = {
                "text_column": [prompt],
                "prompt_tokens_count_column": [turn[self.config.prompt_tokens_column]],
                "output_tokens_count_column": [turn[self.config.output_tokens_column]],
                "relative_timestamp_column": [relative_timestamp],
                **duration_columns(turn, self.config),
            }
            turns.append(
                ConversationTurnData(
                    node_id=f"main_{turn_idx}",
                    agent_id="default",
                    parents=parents,
                    columns=columns,
                )
            )
        return ConversationGraphData(turns=turns)


class SingleTurnTraceFormat(TraceFormatBase):
    """Replay each trace row as an independent conversation on a shared timeline."""

    dataset: Dataset
    _trace_start_timestamp: float

    def __iter__(self) -> Iterable[Dataset]:
        """Yield one timestamp-sorted row at a time for lazy prompt generation."""
        ordered = self.dataset.sort(self.config.timestamp_column)
        if not len(ordered):
            return
        self._trace_start_timestamp = ordered[0][self.config.timestamp_column]
        for index in range(len(ordered)):
            yield ordered.select([index])

    def build_conversation_graph(
        self,
        conversation: Dataset,
        processor: PreTrainedTokenizerBase,
        faker: Faker,
    ) -> ConversationGraphData:
        """Build a single root turn with its offset from the start of the trace.

        :param conversation: One trace row returned by iteration
        :param processor: Tokenizer for generating the synthetic prompt
        :param faker: Seeded synthetic text generator
        :return: An independent conversation preserving its trace arrival time
        """
        graph = super().build_conversation_graph(conversation, processor, faker)
        graph.turns[0].columns["relative_timestamp_column"] = [
            conversation[0][self.config.timestamp_column] - self._trace_start_timestamp
        ]
        return graph


class TraceFormatRegistry(RegistryMixin[type[TraceFormatBase]]):
    @classmethod
    def dispatch(cls, config: TraceDataArgs, dataset: Dataset) -> TraceFormatBase:
        format_from_type = cls.get_registered_object(config.kind)
        if format_from_type is None:
            raise DataNotSupportedError(
                f"Format type '{config.kind}' is not registered."
            )
        return format_from_type(config, dataset)


class TraceExamplesIterable(_BaseExamplesIterable):
    """Custom examples iterable for synthetic prompt generation. Used to avoid
    pre-generating a prompt for every row in the dataset on load."""

    def __init__(
        self,
        config: TraceDataArgs,
        trace_format: TraceFormatBase,
        processor: PreTrainedTokenizerBase,
        random_seed: int,
    ):
        super().__init__()
        self.config = config
        self.format = trace_format
        self.processor = processor
        self._copy_fakers = [
            _seeded_faker(random_seed, copy_index)
            for copy_index in range(config.copies)
        ]
        self.iteration_count = 0

    def __iter__(self) -> Iterable[tuple[int, dict[str, Any]]]:
        self.iteration_count += 1
        samples_count = 0
        pass_offset = 0.0
        # Shared across copies so packing sees the combined timeline.
        packer = TraceSessionTiming(
            min_concurrent_sessions=self.config.min_concurrent_sessions,
            max_concurrent_sessions=self.config.max_concurrent_sessions,
        )
        scaler = TraceSessionTiming(time_scale=self.config.time_scale)
        for copy_index in range(self.config.copies):
            self.format.reset_hash_tables()
            faker_copy = self._copy_fakers[copy_index]
            wait_timing = TraceSessionTiming(
                max_wait=self.config.max_wait,
                max_session_wait=self.config.max_session_wait,
            )
            copy_min = math.inf
            copy_max = -math.inf
            for conv in self.format:  # type: ignore[attr-defined]
                graph_data = self.format.build_conversation_graph(
                    conv, self.processor, faker_copy
                )
                if not graph_data.turns:
                    continue
                wait_timing.apply_wait_caps(graph_data)
                shift_graph_timestamps(graph_data, pass_offset)
                copy_min = min(copy_min, graph_min_timestamp(graph_data))
                copy_max = max(copy_max, graph_max_timestamp(graph_data))
                packer.apply_pack(graph_data)
                scaler.apply_scale(graph_data)
                if self.config.calculate_requeue_delay:
                    derive_requeue_delays(graph_data)
                samples_count += len(graph_data.turns)
                payload = json.dumps(graph_data.model_dump(mode="json"))
                yield (
                    samples_count,
                    {
                        "conversation_turns": (
                            payload.decode() if isinstance(payload, bytes) else payload
                        )
                    },
                )
                self.format.reset()
            if math.isfinite(copy_min):
                pass_offset = copy_min + self.config.copy_offset * (copy_max - copy_min)

    @property
    def is_typed(self) -> bool:
        return True

    @property
    def features(self) -> Features:
        return Features({"conversation_turns": Value("large_string")})

    @property
    def num_shards(self) -> int:
        return 1

    def shuffle_data_sources(
        self,
        generator: np.random.Generator,  # noqa: ARG002
    ) -> TraceExamplesIterable:
        """Returns self as sharding is not implemented yet."""
        return self

    def shard_data_sources(
        self,
        num_shards: int,  # noqa: ARG002
        index: int,  # noqa: ARG002
        contiguous: bool = True,  # noqa: ARG002
    ) -> TraceExamplesIterable:
        """Returns self as sharding is not implemented yet."""
        return self

    def load_state_dict(self, state_dict: dict) -> None:
        """Load the state from a state dict."""
        self.iteration_count = state_dict.get("iteration_count", 0)

    def _init_state_dict(self):
        """Initialize the state dict for the iterable."""
        self._state_dict = {"iteration_count": self.iteration_count}
        return self._state_dict


class TraceDataset(IterableDataset):
    def __init__(
        self,
        config: TraceDataArgs,
        trace_format: TraceFormatBase,
        processor: PreTrainedTokenizerBase,
        random_seed: int,
    ):
        ex_iterable = TraceExamplesIterable(
            config, trace_format, processor, random_seed
        )
        super().__init__(
            ex_iterable=ex_iterable,
            info=DatasetInfo(
                description="Synthetic trace dataset generator",
                features=ex_iterable.features,
            ),
        )

    def set_epoch(self, epoch: int):
        """Set the epoch for the dataset iteration."""
        if hasattr(self._ex_iterable, "iteration_count"):
            self._ex_iterable.iteration_count = epoch


def _validate_api_row(
    row: dict,
    config: TraceDataArgs,
    validate_row: Callable[[dict], None],
) -> None:
    """Validate one API request row during iteration."""
    _validate_row(row, config)
    validate_row(row)


def _validate_row(row: dict, config: TraceDataArgs) -> None:
    n_in = row[config.prompt_tokens_column]
    n_out = row[config.output_tokens_column]
    if n_in < 0 or n_out < 0:
        raise InvalidRowError(
            f"Trace token counts must be non-negative, got "
            f"input_length={n_in}, output_length={n_out}"
        )
    duration = row.get(config.duration_column)
    if duration is not None and float(duration) < 0:
        raise InvalidRowError(
            f"Trace duration column '{config.duration_column}' must be "
            f"non-negative, got {duration}"
        )


def _handle_column_search(config: TraceDataArgs, trace_format: TraceFormatBase) -> None:
    features = Features(
        {
            config.timestamp_column: Value("float"),
            config.prompt_tokens_column: Value("int32"),
            config.output_tokens_column: Value("int32"),
            **dict(trace_format.required_columns()),
        }
    )
    missing = trace_format.find_required_columns(list(features.keys()))
    if missing:
        raise DataNotSupportedError(f"Trace missing required columns: {missing}")
    if not trace_format.has_duration_column():
        packing_suffix = ""
        if (
            config.min_concurrent_sessions is not None
            or config.max_concurrent_sessions is not None
        ):
            packing_suffix = (
                " Concurrent-session packing cannot spread single-request "
                "sessions without recorded durations; add a duration column "
                "to enable min_concurrent_sessions/max_concurrent_sessions."
            )
        logger.warning(
            "Trace duration column '{}' is missing; schedule_turn=idle_gap "
            "and derived requeue delays will treat each request as "
            "instantaneous.{}",
            trace_format.config.duration_column,
            packing_suffix,
        )


@DatasetDeserializerFactory.register(["trace_synthetic"])
class TraceDatasetDeserializer(DatasetDeserializer):
    """Dataset deserializer for all trace formats."""

    def __call__(
        self,
        config: TraceDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int = 42,
    ) -> IterableDataset:
        try:
            dataset = DatasetDeserializerFactory.deserialize(
                config=config.source,
                processor_factory=processor_factory,
                random_seed=random_seed,
            )
        except ValueError as e:
            raise DataNotSupportedError(str(e)) from e
        if not dataset:
            raise DataNotSupportedError(
                f"Trace file has no valid rows: {config.source}"
            )
        trace_format = TraceFormatRegistry.dispatch(config, dataset)
        _handle_column_search(config, trace_format)
        return TraceDataset(config, trace_format, processor_factory(), random_seed)
