from __future__ import annotations

from collections.abc import Callable

from datasets import Dataset, IterableDataset, load_dataset
from datasets.exceptions import (
    DataFilesNotFoundError,
    DatasetNotFoundError,
    FileNotFoundDatasetsError,
)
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
from guidellm.schemas.data.deserializers.benchmarks import (
    BENCHMARK_ALIASES,
    BENCHMARK_PRESETS,
    BenchmarkDataArgs,
    BenchmarkPreset,
    resolve_benchmark_name,
)

__all__ = ["BenchmarkDatasetDeserializer"]


@DatasetDeserializerFactory.register(list(BENCHMARK_ALIASES.keys()))
class BenchmarkDatasetDeserializer(DatasetDeserializer):
    """Deserializer for self-contained HuggingFace benchmark prompt datasets.

    Provides the same read-in behavior AIPerf offers for GSM8K, MATH-500,
    HumanEval, MBPP, and MT-Bench: the user names the benchmark via ``kind`` and
    the HuggingFace source, subset, split, and prompt column are supplied by the
    preset. Rows are normalized to the standard GuideLLM column shapes so the
    stock column mapper handles them without any extra configuration.
    """

    def __call__(
        self,
        config: BenchmarkDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> Dataset:
        _ = (processor_factory, random_seed)

        name = resolve_benchmark_name(config.kind)
        preset = BENCHMARK_PRESETS[name]

        split = config.split or preset.split
        subset = config.subset if config.subset is not None else preset.subset

        dataset = self._load(preset, subset=subset, split=split, config=config)

        if preset.mode == "single":
            return self._build_single_turn(dataset, preset, name, config.samples)

        multi_turn = (
            preset.multi_turn if config.multi_turn is None else config.multi_turn
        )
        return self._build_turns_list(
            dataset, preset, name, config.samples, multi_turn=multi_turn
        )

    @staticmethod
    def _load(
        preset: BenchmarkPreset,
        *,
        subset: str | None,
        split: str,
        config: BenchmarkDataArgs,
    ) -> Dataset | IterableDataset:
        load_kwargs = dict(config.load_kwargs)
        if subset is not None:
            load_kwargs.setdefault("name", subset)
        # When the user caps the run with ``samples=N`` (N > 0), stream the split
        # so only the rows actually consumed are downloaded. The build loops stop
        # iterating once ``samples`` rows are collected, so streaming turns that
        # early stop into a bounded download instead of pulling the whole split
        # and discarding the remainder. ``samples <= 0`` keeps the original
        # eager, full-split load. The user may still override via ``load_kwargs``.
        if config.samples > 0:
            load_kwargs.setdefault("streaming", True)
        try:
            return load_dataset(preset.source, split=split, **load_kwargs)
        except (
            FileNotFoundDatasetsError,
            DatasetNotFoundError,
            DataFilesNotFoundError,
        ) as err:
            raise DataNotSupportedError(
                f"Failed to load benchmark dataset '{preset.source}' "
                f"(split={split}, subset={subset}). If the dataset is gated, "
                f"authenticate with 'huggingface-cli login' and accept its terms "
                f"on the HuggingFace dataset page. HF error: {err}"
            ) from err

    @staticmethod
    def _cap_reached(count: int, samples: int) -> bool:
        """Whether enough rows have been collected to stop reading.

        Breaking the instant the cap is reached -- rather than at the top of the
        next iteration -- means a streaming source yields exactly ``samples``
        rows and no speculative lookahead row, so only the rows actually used are
        downloaded.
        """
        return samples > 0 and count >= samples

    def _build_single_turn(
        self,
        dataset: Dataset | IterableDataset,
        preset: BenchmarkPreset,
        name: str,
        samples: int,
    ) -> Dataset:
        self._require_column(dataset, preset.text_column, preset.source)
        prompts: list[str] = []
        # samples == 0 collects nothing; a negative samples reads the whole split.
        if samples != 0:
            for row in dataset:
                value = row.get(preset.text_column)
                if value is None:
                    continue
                text = str(value).strip()
                if not text:
                    continue
                prompts.append(text)
                if self._cap_reached(len(prompts), samples):
                    break
        return build_single_turn_dataset(prompts, source_name=name)

    def _build_turns_list(
        self,
        dataset: Dataset | IterableDataset,
        preset: BenchmarkPreset,
        name: str,
        samples: int,
        *,
        multi_turn: bool,
    ) -> Dataset:
        self._require_column(dataset, preset.text_column, preset.source)

        if not multi_turn:
            prompts: list[str] = []
            if samples != 0:
                for row in dataset:
                    turns = normalize_turns(row.get(preset.text_column) or [])
                    if not turns:
                        continue
                    prompts.append(turns[0])
                    if self._cap_reached(len(prompts), samples):
                        break
            return build_single_turn_dataset(prompts, source_name=name)

        conversations: list[list[str]] = []
        if samples != 0:
            for row in dataset:
                turns = normalize_turns(row.get(preset.text_column) or [])
                if not turns:
                    continue
                conversations.append(turns)
                if self._cap_reached(len(conversations), samples):
                    break
        return build_multi_turn_dataset(conversations, source_name=name)

    @staticmethod
    def _require_column(
        dataset: Dataset | IterableDataset, column: str, source: str
    ) -> None:
        columns = dataset.column_names
        if columns is not None and column not in columns:
            raise DataNotSupportedError(
                f"Benchmark dataset '{source}' has no column '{column}'. "
                f"Available columns: {columns}."
            )
