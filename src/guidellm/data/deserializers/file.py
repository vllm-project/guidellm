from __future__ import annotations

import codecs
import glob
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pandas as pd
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

from guidellm.data.deserializers.deserializer import (
    DataNotSupportedError,
    DatasetDeserializer,
    DatasetDeserializerFactory,
)
from guidellm.data.schemas import DatasetDictType
from guidellm.schemas.data.deserializers import DBFileDataArgs, FileDataArgs

__all__ = [
    "ArrowFileDatasetDeserializer",
    "CSVFileDatasetDeserializer",
    "DBFileDatasetDeserializer",
    "HDF5FileDatasetDeserializer",
    "JSONFileDatasetDeserializer",
    "ParquetFileDatasetDeserializer",
    "TarFileDatasetDeserializer",
    "TextFileDatasetDeserializer",
]


def _ensure_file_has_content(path: Path) -> None:
    """
    Raise a clear error when a local data file is empty or only whitespace.

    Without this check an empty file fails deep inside the loaders with errors
    that never mention the file, such as ``RuntimeError: coroutine raised
    StopIteration`` for JSON or ``DatasetGenerationError`` for CSV, or loads as
    zero rows and fails later in the benchmark.

    The bytes are decoded as UTF-8 so Unicode whitespace such as U+00A0 and a
    leading byte order mark also count as empty. An incremental decoder keeps a
    character that is split across two chunks intact. Invalid bytes become
    U+FFFD, which is not whitespace, so binary formats such as Parquet, Arrow
    and tar always count as having content.

    :param path: Literal path to the local data file.
    :raises ValueError: If the file has no non-whitespace content.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
    with path.open("rb") as file:
        while chunk := file.read(64 * 1024):
            if decoder.decode(chunk).strip():
                return
    if decoder.decode(b"", final=True).strip():
        return

    raise ValueError(
        f"Dataset file {path} is empty or contains only whitespace, "
        "so there are no requests to benchmark."
    )


def _load_file_dataset(loader: str, path: Path, **load_kwargs: Any) -> DatasetDictType:
    """
    Load one local file through a Hugging Face dataset loader.

    Escape glob characters so a concrete file path cannot select other files.

    :param loader: The ``datasets`` loader name (e.g. ``"json"``, ``"csv"``).
    :param path: Literal path to the local data file.
    :param load_kwargs: Additional keyword arguments forwarded to ``load_dataset``.
    :return: The loaded dataset or dictionary of dataset splits.
    :raises ValueError: If the file is empty or contains only whitespace.
    """
    _ensure_file_has_content(path)
    return load_dataset(loader, data_files=glob.escape(str(path)), **load_kwargs)


@DatasetDeserializerFactory.register("text_file")
class TextFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)  # Ignore unused args format errors

        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() not in {".txt", ".text"}
        ):
            raise DataNotSupportedError(
                "Unsupported data for TextFileDatasetDeserializer, "
                f"expected str or Path to a local .txt or .text file, got {path}"
            )

        _ensure_file_has_content(path)
        with path.open() as file:
            lines = file.readlines()

        return Dataset.from_dict({"text": lines}, **config.load_kwargs)


@DatasetDeserializerFactory.register("csv_file")
class CSVFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)

        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() != ".csv"
        ):
            raise DataNotSupportedError(
                "Unsupported data for CSVFileDatasetDeserializer, "
                f"expected str or Path to a valid local .csv file, got {path}"
            )

        return _load_file_dataset("csv", path, **config.load_kwargs)


@DatasetDeserializerFactory.register("json_file")
class JSONFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)
        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() not in {".json", ".jsonl"}
        ):
            raise DataNotSupportedError(
                f"Unsupported data for JSONFileDatasetDeserializer, "
                f"expected str or Path to a local .json or .jsonl file, got {path}"
            )

        return _load_file_dataset("json", path, **config.load_kwargs)


@DatasetDeserializerFactory.register("parquet_file")
class ParquetFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)
        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() != ".parquet"
        ):
            raise DataNotSupportedError(
                f"Unsupported data for ParquetFileDatasetDeserializer, "
                f"expected str or Path to a local .parquet file, got {path}"
            )

        return _load_file_dataset("parquet", path, **config.load_kwargs)


@DatasetDeserializerFactory.register("arrow_file")
class ArrowFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)
        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() != ".arrow"
        ):
            raise DataNotSupportedError(
                f"Unsupported data for ArrowFileDatasetDeserializer, "
                f"expected str or Path to a local .arrow file, got {path}"
            )

        return _load_file_dataset("arrow", path, **config.load_kwargs)


@DatasetDeserializerFactory.register("hdf5_file")
class HDF5FileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)
        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() not in {".hdf5", ".h5"}
        ):
            raise DataNotSupportedError(
                f"Unsupported data for HDF5FileDatasetDeserializer, "
                f"expected str or Path to a local .hdf5 or .h5 file, got {path}"
            )

        return Dataset.from_pandas(pd.read_hdf(str(path)), **config.load_kwargs)


@DatasetDeserializerFactory.register("db_file")
class DBFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: DBFileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)

        if config.uri.scheme != "sqlite":
            raise ValueError(
                "Unsupported database URI scheme "
                f"{config.uri.scheme!r}; only 'sqlite' is supported."
            )
        if config.uri.host is not None:
            raise ValueError("SQLite database URIs must not include a host.")

        if not config.uri.path:
            raise ValueError("SQLite database URI must include a path.")
        database_path = unquote(config.uri.path.removeprefix("/"))

        with closing(sqlite3.connect(database_path)) as connection:
            return Dataset.from_sql(con=connection, **config.load_kwargs)


@DatasetDeserializerFactory.register("tar_file")
class TarFileDatasetDeserializer(DatasetDeserializer):
    def __call__(
        self,
        config: FileDataArgs,
        processor_factory: Callable[[], PreTrainedTokenizerBase],
        random_seed: int,
    ) -> DatasetDictType:
        _ = (processor_factory, random_seed)
        if (
            not (path := config.path).exists()
            or not path.is_file()
            or path.suffix.lower() != ".tar"
        ):
            raise DataNotSupportedError(
                f"Unsupported data for TarFileDatasetDeserializer, "
                f"expected str or Path to a local .tar file, got {path}"
            )

        return _load_file_dataset("webdataset", path, **config.load_kwargs)
