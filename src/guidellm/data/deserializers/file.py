from __future__ import annotations

import glob
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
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


def _load_file_dataset(loader: str, path: Path, **load_kwargs: Any) -> DatasetDictType:
    """
    Load one local file through a Hugging Face dataset loader.

    Escape glob characters so a concrete file path cannot select other files.

    :param loader: The ``datasets`` loader name (e.g. ``"json"``, ``"csv"``).
    :param path: Literal path to the local data file.
    :param load_kwargs: Additional keyword arguments forwarded to ``load_dataset``.
    :return: The loaded dataset or dictionary of dataset splits.
    """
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

        # The datasets cache identifies a connection by its id(), which Python reuses
        # after the connection is closed, so a later load with the same query could
        # return rows from another database. Load into memory through a throwaway
        # cache instead.
        with (
            closing(sqlite3.connect(database_path)) as connection,
            TemporaryDirectory() as cache_dir,
        ):
            load_kwargs = {
                **config.load_kwargs,
                "cache_dir": cache_dir,
                "keep_in_memory": True,
            }
            return Dataset.from_sql(con=connection, **load_kwargs)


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
