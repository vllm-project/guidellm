"""
Unit tests for guidellm.data.deserializers.file module.

### WRITTEN BY AI ###
"""

import csv
import io
import json
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from datasets.packaged_modules.sql import sql as hf_sql
from pyarrow import ipc

from guidellm.data.deserializers.deserializer import (
    DataNotSupportedError,
    DatasetDeserializerFactory,
)
from guidellm.data.deserializers.file import (
    ArrowFileDatasetDeserializer,
    CSVFileDatasetDeserializer,
    DBFileDatasetDeserializer,
    HDF5FileDatasetDeserializer,
    JSONFileDatasetDeserializer,
    ParquetFileDatasetDeserializer,
    TarFileDatasetDeserializer,
    TextFileDatasetDeserializer,
)
from guidellm.schemas.data import DBFileDataArgs, FileDataArgs


def processor_factory():
    return None


###################
# Tests text file deserializer
###################


@pytest.mark.sanity
def test_text_file_deserializer_success(tmp_path):
    """TextFileDatasetDeserializer reads .txt file into Dataset.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "sample.txt"
    file_content = ["hello\n", "world\n"]
    file_path.write_text("".join(file_content))

    deserializer = TextFileDatasetDeserializer()
    config = FileDataArgs(
        kind="text_file", path=file_path, load_kwargs={"split": "train"}
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=123
    )

    assert isinstance(dataset, Dataset)
    assert dataset["text"] == file_content
    assert len(dataset) == 2


@pytest.mark.sanity
def test_text_file_deserializer_file_not_exists(tmp_path):
    """TextFileDatasetDeserializer raises DataNotSupportedError for missing file.

    ### WRITTEN BY AI ###
    """
    deserializer = TextFileDatasetDeserializer()
    config = FileDataArgs(
        kind="text_file", path=tmp_path / "missing.txt", load_kwargs={"split": "train"}
    )

    with pytest.raises(DataNotSupportedError):
        deserializer(
            config=config, processor_factory=processor_factory(), random_seed=0
        )


@pytest.mark.sanity
def test_text_file_deserializer_not_a_file(tmp_path):
    """TextFileDatasetDeserializer raises DataNotSupportedError for directory.

    ### WRITTEN BY AI ###
    """
    directory = tmp_path / "folder"
    directory.mkdir()
    deserializer = TextFileDatasetDeserializer()
    config = FileDataArgs(
        kind="text_file", path=directory, load_kwargs={"split": "train"}
    )

    with pytest.raises(DataNotSupportedError):
        deserializer(
            config=config, processor_factory=processor_factory(), random_seed=0
        )


@pytest.mark.sanity
def test_text_file_deserializer_invalid_file_extension(tmp_path):
    """TextFileDatasetDeserializer raises DataNotSupportedError for wrong extension.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "data.ttl"
    file_path.write_text("hello")
    deserializer = TextFileDatasetDeserializer()
    config = FileDataArgs(
        kind="text_file", path=file_path, load_kwargs={"split": "train"}
    )

    with pytest.raises(DataNotSupportedError):
        deserializer(
            config=config, processor_factory=processor_factory(), random_seed=0
        )


###################
# Tests parquet file deserializer
###################


def create_parquet_file(path: Path):
    table = pa.Table.from_pydict({"text": ["hello", "world"]})
    pq.write_table(table, path)


@pytest.mark.sanity
def test_parquet_file_deserializer_success(tmp_path):
    """ParquetFileDatasetDeserializer reads .parquet file into Dataset.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "sample.parquet"
    create_parquet_file(file_path)

    deserializer = ParquetFileDatasetDeserializer()
    config = FileDataArgs(
        kind="parquet_file", path=file_path, load_kwargs={"split": "train"}
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=42
    )

    assert isinstance(dataset, Dataset)
    assert dataset.column_names == ["text"]
    assert dataset["text"] == ["hello", "world"]
    assert len(dataset["text"]) == 2


@pytest.mark.sanity
def test_parquet_file_deserializer_file_not_exists(tmp_path):
    """ParquetFileDatasetDeserializer raises DataNotSupportedError for missing file.

    ### WRITTEN BY AI ###
    """
    deserializer = ParquetFileDatasetDeserializer()
    config = FileDataArgs(
        kind="parquet_file",
        path=tmp_path / "missing.parquet",
        load_kwargs={"split": "train"},
    )

    with pytest.raises(DataNotSupportedError):
        deserializer(
            config=config, processor_factory=processor_factory(), random_seed=3
        )


###################
# Tests csv file deserializer
###################


def create_csv_file(path: Path):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["text"])
    writer.writerow(["hello world"])
    with path.open("w") as f:
        f.write(output.getvalue())


@pytest.mark.sanity
def test_csv_file_deserializer_success(tmp_path):
    """CSVFileDatasetDeserializer reads .csv file into Dataset.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "sample.csv"
    create_csv_file(file_path)

    deserializer = CSVFileDatasetDeserializer()
    config = FileDataArgs(
        kind="csv_file",
        path=file_path,
        load_kwargs={"split": "train"},
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=43
    )

    assert isinstance(dataset, Dataset)
    assert dataset["text"] == ["hello world"]
    assert len(dataset) == 1


###################
# Tests json file deserializer
###################


@pytest.mark.sanity
def test_json_file_deserializer_success(tmp_path):
    """JSONFileDatasetDeserializer reads .json file into Dataset.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "sample.json"
    file_content = '{"text": "hello world"}\n'
    file_path.write_text("".join(file_content))

    deserializer = JSONFileDatasetDeserializer()
    config = FileDataArgs(
        kind="json_file",
        path=file_path,
        load_kwargs={"split": "train"},
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=123
    )

    assert isinstance(dataset, Dataset)
    assert dataset["text"] == ["hello world"]
    assert len(dataset) == 1


@pytest.mark.regression
@pytest.mark.parametrize(
    ("kind", "suffix", "content"),
    [
        ("json_file", ".json", '{"text": "hello world"}\n'),
        ("csv_file", ".csv", "text\nhello world\n"),
    ],
)
def test_file_deserializers_return_dataset_with_info(tmp_path, kind, suffix, content):
    """File deserializers return a Dataset exposing ``.info`` (regression for the
    'DatasetDict' object has no attribute 'info' error during column mapping).

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / f"sample{suffix}"
    file_path.write_text(content)

    deserializer_cls = {
        "json_file": JSONFileDatasetDeserializer,
        "csv_file": CSVFileDatasetDeserializer,
    }[kind]
    config = FileDataArgs(kind=kind, path=file_path, load_kwargs={"split": "train"})

    dataset = deserializer_cls()(
        config=config, processor_factory=processor_factory(), random_seed=7
    )

    assert isinstance(dataset, Dataset)
    # The column mapper accesses dataset.info.dataset_name; DatasetDict lacks .info.
    assert dataset.info is not None


@pytest.mark.regression
@pytest.mark.parametrize(
    ("kind", "suffix"),
    [
        ("csv_file", ".csv"),
        ("json_file", ".jsonl"),
        ("parquet_file", ".parquet"),
        ("arrow_file", ".arrow"),
        ("tar_file", ".tar"),
    ],
)
@pytest.mark.parametrize("special_component", ["filename", "directory"])
def test_file_deserializers_read_literal_paths(
    tmp_path, kind, suffix, special_component
):
    """Read the requested file when its path also matches another file as a glob.

    ## WRITTEN BY AI ##
    """
    if special_component == "filename":
        requested_path = tmp_path / f"samples[1]{suffix}"
        other_path = tmp_path / f"samples1{suffix}"
    else:
        requested_path = tmp_path / "shard[1]" / f"samples{suffix}"
        other_path = tmp_path / "shard1" / f"samples{suffix}"

    for path, text in [(requested_path, "requested"), (other_path, "other")]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "csv_file":
            path.write_text(f"text\n{text}\n")
        elif kind == "json_file":
            path.write_text(json.dumps({"text": text}) + "\n")
        elif kind == "parquet_file":
            pq.write_table(pa.Table.from_pydict({"text": [text]}), path)
        elif kind == "arrow_file":
            table = pa.Table.from_pydict({"text": [text]})
            with (
                pa.OSFile(str(path), "wb") as sink,
                ipc.RecordBatchFileWriter(sink, table.schema) as writer,
            ):
                writer.write_table(table)
        else:
            content = text.encode()
            with tarfile.open(path, "w") as tar:
                info = tarfile.TarInfo(name="sample.txt")
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))

    dataset = DatasetDeserializerFactory.deserialize(
        FileDataArgs(kind=kind, path=requested_path),
        processor_factory=processor_factory,
        random_seed=0,
    )

    assert list(dataset["txt" if kind == "tar_file" else "text"]) == ["requested"]


###################
# Tests arrow file deserializer
###################


@pytest.mark.sanity
def test_arrow_file_deserializer_success(monkeypatch, tmp_path):
    """ArrowFileDatasetDeserializer reads .arrow file into Dataset.

    ### WRITTEN BY AI ###
    """
    table = pa.Table.from_pydict({"text": ["hello", "world"]})
    file_path = tmp_path / "sample.arrow"

    with (
        pa.OSFile(str(file_path), "wb") as sink,
        ipc.RecordBatchFileWriter(sink, table.schema) as writer,
    ):
        writer.write_table(table)

    deserializer = ArrowFileDatasetDeserializer()
    config = FileDataArgs(
        kind="arrow_file", path=file_path, load_kwargs={"split": "train"}
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=42
    )

    assert isinstance(dataset, Dataset)
    assert dataset.num_rows == 2


###################
# Tests HDF5 file deserializer
###################


@pytest.mark.skip(
    reason="add pyproject extras group in the future \
                to install hdf5 dependency such as pytables & h5py"
)
def test_hdf5_file_deserializer_success(tmp_path):
    """HDF5FileDatasetDeserializer reads .h5 file into Dataset.

    ### WRITTEN BY AI ###
    """
    df_sample = pd.DataFrame({"text": ["hello", "world"]})
    file_path = tmp_path / "sample.h5"
    df_sample.to_hdf(str(file_path), key="data", mode="w", format="fixed")

    deserializer = HDF5FileDatasetDeserializer()
    config = FileDataArgs(
        kind="hdf5_file", path=file_path, load_kwargs={"split": "train"}
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=1
    )

    assert isinstance(dataset, Dataset)
    assert dataset.num_rows == 2
    assert dataset["text"] == ["hello", "world"]


##################
# Tests DB file deserializer
###################


def write_sqlite_db(path: Path, texts: list[str]):
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("DROP TABLE IF EXISTS samples")
        connection.execute("CREATE TABLE samples (text TEXT)")
        connection.executemany(
            "INSERT INTO samples (text) VALUES (?)", [(text,) for text in texts]
        )
        connection.commit()


def load_sqlite_db(path: Path, **load_kwargs) -> Dataset:
    return DBFileDatasetDeserializer()(
        config=DBFileDataArgs(
            kind="db_file",
            uri=f"sqlite:///{quote(path.as_posix(), safe='/')}",
            load_kwargs={"sql": "SELECT text FROM samples", **load_kwargs},
        ),
        processor_factory=processor_factory(),
        random_seed=1,
    )


@pytest.mark.sanity
def test_db_file_deserializer_success(tmp_path):
    """DBFileDatasetDeserializer reads .db file into Dataset.

    ## WRITTEN BY AI ##
    """
    db_path = tmp_path / "sample #1.db"
    write_sqlite_db(db_path, ["hello", "world"])
    database_uri = f"sqlite:///{quote(db_path.as_posix(), safe='/')}"

    deserializer = DBFileDatasetDeserializer()
    config = DBFileDataArgs(
        kind="db_file",
        uri=database_uri,
        load_kwargs={"sql": "SELECT * FROM samples"},
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=1
    )

    assert isinstance(dataset, Dataset)
    assert dataset.num_rows == 2
    assert dataset["text"] == ["hello", "world"]


@pytest.mark.sanity
def test_db_file_deserializer_rejects_unsupported_uri_scheme():
    """DBFileDatasetDeserializer only supports SQLite database URIs.

    ## WRITTEN BY AI ##
    """
    config = DBFileDataArgs(
        kind="db_file",
        uri="postgresql://localhost/prompts",
        load_kwargs={"sql": "SELECT * FROM samples"},
    )

    with pytest.raises(ValueError, match="only 'sqlite' is supported"):
        DBFileDatasetDeserializer()(
            config=config,
            processor_factory=processor_factory(),
            random_seed=1,
        )


@pytest.fixture
def reused_connection_id(monkeypatch):
    """Give every connection the same id in the ``datasets`` SQL cache key.

    Python only sometimes reuses the id of a closed connection, so without this
    the tests could pass even when loads share a cache.

    ## WRITTEN BY AI ##
    """
    monkeypatch.setattr(hf_sql, "id", lambda _: 1, raising=False)


@pytest.mark.regression
@pytest.mark.usefixtures("reused_connection_id")
def test_db_file_deserializer_same_query_on_different_databases(tmp_path):
    """The same query returns each database's own rows, not rows cached from
    another database.

    ## WRITTEN BY AI ##
    """
    for index in range(2):
        db_path = tmp_path / f"{index}.db"
        write_sqlite_db(db_path, [f"row {index}"])

        assert load_sqlite_db(db_path)["text"] == [f"row {index}"]


@pytest.mark.regression
@pytest.mark.usefixtures("reused_connection_id")
def test_db_file_deserializer_reads_updated_database(tmp_path):
    """Loading a database again after it changes returns the new rows.

    ## WRITTEN BY AI ##
    """
    db_path = tmp_path / "samples.db"
    for index in range(2):
        write_sqlite_db(db_path, [f"row {index}"])

        assert load_sqlite_db(db_path)["text"] == [f"row {index}"]


@pytest.mark.regression
def test_db_file_deserializer_ignores_cache_load_kwargs(tmp_path):
    """Cache settings in ``load_kwargs`` are accepted but do not keep a cache.

    ## WRITTEN BY AI ##
    """
    db_path = tmp_path / "samples.db"
    cache_dir = tmp_path / "cache"
    write_sqlite_db(db_path, ["hello"])

    dataset = load_sqlite_db(db_path, cache_dir=str(cache_dir), keep_in_memory=False)

    assert dataset["text"] == ["hello"]
    assert dataset.cache_files == []
    assert not cache_dir.exists()


##################
# Tests Tar file deserializer
###################


def create_simple_tar(tar_path: str):
    content = b"hello world\nthis is a tar file\n"
    with tarfile.open(tar_path, "w") as tar:
        data_stream = io.BytesIO(content)
        info = tarfile.TarInfo(name="sample.txt")
        info.size = len(content)
        tar.addfile(info, data_stream)


@pytest.mark.sanity
def test_tar_file_deserializer_success(tmp_path):
    """TarFileDatasetDeserializer reads .tar file into Dataset.

    ### WRITTEN BY AI ###
    """
    file_path = tmp_path / "sample.tar"
    create_simple_tar(str(file_path))

    deserializer = TarFileDatasetDeserializer()
    config = FileDataArgs(
        kind="tar_file", path=file_path, load_kwargs={"split": "train"}
    )

    dataset = deserializer(
        config=config, processor_factory=processor_factory(), random_seed=43
    )

    assert isinstance(dataset, Dataset)
    assert dataset.num_rows == 1
