import json
from pathlib import Path
from typing import Literal

import pytest
import yaml

from guidellm.benchmark.outputs.output import GenerativeBenchmarkerOutput
from guidellm.benchmark.outputs.serialized import (
    GenerativeBenchmarkerSerialized,
)
from guidellm.benchmark.schemas import (
    GenerativeAudioMetricsSummary,
    GenerativeBenchmarksReport,
)
from guidellm.scheduler import ConcurrentStrategy
from guidellm.schemas import (
    GenerativeRequestStats,
    RequestInfo,
    RequestTimings,
    UsageMetrics,
)
from guidellm.schemas.benchmark import (
    BenchmarkScenario,
    JSONBenchmarkOutputArgs,
    YAMLBenchmarkOutputArgs,
)
from tests.unit.benchmark.html_report_fixtures import make_benchmark, report


@pytest.fixture
def minimal_report() -> GenerativeBenchmarksReport:
    """
    Create a GenerativeBenchmarksReport for testing serialization.
    """
    config = BenchmarkScenario.model_validate(
        {
            "spec": {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000/v1",
                    "model": "test-model",
                },
                "data": [{"kind": "huggingface", "source": "test_data.jsonl"}],
                "profile": {"kind": "constant", "rate": 10.0},
            },
        }
    )
    return GenerativeBenchmarksReport(config=config)


@pytest.fixture
def file_path_report(tmp_path: Path) -> GenerativeBenchmarksReport:
    """
    Create a report whose benchmark args contain nested Path values.

    ## WRITTEN BY AI ##
    """
    args = BenchmarkScenario.model_validate(
        {
            "spec": {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000/v1",
                    "model": "test-model",
                },
                "profile": {"kind": "sweep"},
                "data": [
                    {
                        "kind": "json_file",
                        "path": tmp_path / "data.jsonl",
                        "load_kwargs": {"split": "train"},
                    }
                ],
                "tokenizer": {"kind": "huggingface_auto", "model": "test-model"},
                "data_column_mapper": {"kind": "generative_column_mapper"},
                "data_preprocessors": [],
                "data_finalizer": {"kind": "generative"},
                "data_loader": {"kind": "pytorch"},
            },
        }
    )
    return GenerativeBenchmarksReport(config=args)


class TestResolveFormatType:
    """
    Tests that resolve() propagates the format key correctly.

    ## WRITTEN BY AI ##
    """

    def test_resolve_yaml_alias_sets_format_type(self, tmp_path: Path):
        """
        Resolving with YAMLBenchmarkOutputArgs should produce a handler
        with format_type='yaml'.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerOutput.resolve(
            YAMLBenchmarkOutputArgs(path=tmp_path / "benchmarks.yaml")
        )
        assert isinstance(handler, GenerativeBenchmarkerSerialized)
        assert handler.format_type == "yaml"

    def test_resolve_json_alias_sets_format_type(self, tmp_path: Path):
        """
        Resolving with JSONBenchmarkOutputArgs should produce a handler
        with format_type='json'.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerOutput.resolve(
            JSONBenchmarkOutputArgs(path=tmp_path / "benchmarks.json")
        )
        assert isinstance(handler, GenerativeBenchmarkerSerialized)
        assert handler.format_type == "json"

    def test_resolve_explicit_yaml_filename(self, tmp_path: Path):
        """
        Resolving with an explicit path should produce a handler
        whose output_path matches.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerOutput.resolve(
            YAMLBenchmarkOutputArgs(path=tmp_path / "results.yaml")
        )
        assert isinstance(handler, GenerativeBenchmarkerSerialized)
        assert handler.output_path == tmp_path / "results.yaml"


class TestFinalizeFormats:
    """
    Tests that finalize() writes the correct file format.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.asyncio
    async def test_finalize_yaml_writes_yaml_file(
        self, tmp_path: Path, minimal_report: GenerativeBenchmarksReport
    ):
        """
        A handler with format_type='yaml' should write a .yaml file
        containing valid YAML content.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerSerialized(
            output_path=tmp_path, format_type="yaml"
        )
        result_path = await handler.finalize(minimal_report)

        assert result_path.suffix == ".yaml"
        assert result_path.name == "benchmarks.yaml"
        assert result_path.exists()

        content = result_path.read_text()
        # JSON is valid YAML, so verify the output is not JSON
        # to confirm YAML was actually written
        with pytest.raises(json.JSONDecodeError):
            json.loads(content)
        parsed = yaml.safe_load(content)
        assert isinstance(parsed, dict)
        assert "config" in parsed

    @pytest.mark.asyncio
    async def test_finalize_json_writes_json_file(
        self, tmp_path: Path, minimal_report: GenerativeBenchmarksReport
    ):
        """
        A handler with format_type='json' should write a .json file
        containing valid JSON content.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerSerialized(
            output_path=tmp_path, format_type="json"
        )
        result_path = await handler.finalize(minimal_report)

        assert result_path.suffix == ".json"
        assert result_path.name == "benchmarks.json"
        assert result_path.exists()

        content = result_path.read_text()
        parsed = json.loads(content)
        assert isinstance(parsed, dict)
        assert "config" in parsed

    @pytest.mark.asyncio
    async def test_finalize_json_serializes_nested_paths(
        self, tmp_path: Path, file_path_report: GenerativeBenchmarksReport
    ):
        """
        JSON report serialization should convert nested Path values to strings.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerSerialized(
            output_path=tmp_path, format_type="json"
        )
        result_path = await handler.finalize(file_path_report)

        parsed = json.loads(result_path.read_text())
        assert parsed["config"]["spec"]["data"][0]["path"] == str(
            tmp_path / "data.jsonl"
        )

    @pytest.mark.asyncio
    async def test_finalize_yaml_serializes_nested_paths(
        self, tmp_path: Path, file_path_report: GenerativeBenchmarksReport
    ):
        """
        YAML report serialization should emit nested Path values as safe strings.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerSerialized(
            output_path=tmp_path, format_type="yaml"
        )
        result_path = await handler.finalize(file_path_report)

        parsed = yaml.safe_load(result_path.read_text())
        assert parsed["config"]["spec"]["data"][0]["path"] == str(
            tmp_path / "data.jsonl"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("format_type", ["json", "yaml"])
    async def test_finalize_serializes_audio_frames_and_summary_metrics(
        self,
        tmp_path: Path,
        format_type: Literal["json", "yaml"],
    ) -> None:
        """Serialize the stored sample count and aggregate audio summary metrics.

        :param tmp_path: Temporary directory for the serialized report.
        :param format_type: Serialization format to exercise.
        :return: None.
        :raises AssertionError: If serialized metric names or values differ.
        :raises OSError: If the report cannot be written.
        ## WRITTEN BY AI ##
        """
        stats = GenerativeRequestStats(
            request_id="audio-serialized",
            info=RequestInfo(
                request_id="audio-serialized",
                status="completed",
                timings=RequestTimings(request_start=1, request_end=2, resolve_end=2),
            ),
            input_metrics=UsageMetrics(),
            output_metrics=UsageMetrics(
                audio_samples=2400,
                audio_seconds=0.1,
                audio_rtf=0.5,
            ),
        )
        benchmark = make_benchmark(
            strategy=ConcurrentStrategy(streams=1),
            rps=1.0,
            tps=0.0,
        )
        benchmark.metrics.audio = GenerativeAudioMetricsSummary.compile([stats], [], [])
        benchmark.metrics.audio.audio_throughput = 0.01
        benchmark.metrics.audio.aggregate_rtf = 0.5

        path = await GenerativeBenchmarkerSerialized(
            output_path=tmp_path / f"audio.{format_type}",
            format_type=format_type,
        ).finalize(report(benchmark))
        content = path.read_text()
        parsed = (
            json.loads(content) if format_type == "json" else yaml.safe_load(content)
        )
        audio = parsed["benchmarks"][0]["metrics"]["audio"]

        assert audio["samples"]["output"]["successful"]["mean"] == 2400
        assert audio["seconds"]["output"]["successful"]["mean"] == pytest.approx(0.1)
        assert audio["audio_throughput"] == pytest.approx(0.01)
        assert audio["aggregate_rtf"] == pytest.approx(0.5)

    @pytest.mark.asyncio
    async def test_finalize_explicit_path_keeps_requested_format(
        self, tmp_path: Path, minimal_report: GenerativeBenchmarksReport
    ):
        """
        An explicit file path is written as-is, in the format the user asked for.

        The suffix does not pick the format: `--output kind=json,path=foo.yaml`
        writes JSON, because that is what the user asked for.

        ## WRITTEN BY AI ##
        """
        explicit_path = tmp_path / "my_report.yaml"
        handler = GenerativeBenchmarkerSerialized(
            output_path=explicit_path, format_type="json"
        )
        result_path = await handler.finalize(minimal_report)

        assert result_path == explicit_path
        assert result_path.exists()

        parsed = json.loads(result_path.read_text())
        assert isinstance(parsed, dict)
        assert "config" in parsed

    @pytest.mark.asyncio
    async def test_finalize_yaml_to_yaml_path(
        self, tmp_path: Path, minimal_report: GenerativeBenchmarksReport
    ):
        """
        A yaml handler writing a .yaml path still produces YAML, not JSON.

        ## WRITTEN BY AI ##
        """
        explicit_path = tmp_path / "my_report.yaml"
        handler = GenerativeBenchmarkerSerialized(
            output_path=explicit_path, format_type="yaml"
        )
        result_path = await handler.finalize(minimal_report)

        content = result_path.read_text()
        # JSON is valid YAML, so verify the output is not JSON
        # to confirm YAML was actually written
        with pytest.raises(json.JSONDecodeError):
            json.loads(content)
        assert "config" in yaml.safe_load(content)

    @pytest.mark.regression
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("format_type", "file_name"),
        [("json", "results/run1"), ("yaml", "report.txt")],
    )
    async def test_finalize_path_without_known_suffix(
        self,
        tmp_path: Path,
        minimal_report: GenerativeBenchmarksReport,
        format_type: str,
        file_name: str,
    ):
        """
        A path with no .json/.yaml suffix is written, not rejected.

        Before, the suffix chose the format and an unrecognized one raised after
        the benchmarks had already run, discarding the results.

        ## WRITTEN BY AI ##
        """
        explicit_path = tmp_path / file_name
        handler = GenerativeBenchmarkerSerialized(
            output_path=explicit_path, format_type=format_type
        )
        result_path = await handler.finalize(minimal_report)

        assert result_path == explicit_path
        content = result_path.read_text()
        if format_type == "json":
            parsed = json.loads(content)
        else:
            with pytest.raises(json.JSONDecodeError):
                json.loads(content)
            parsed = yaml.safe_load(content)
        assert "config" in parsed

    @pytest.mark.regression
    @pytest.mark.asyncio
    async def test_finalize_warns_when_suffix_names_another_format(
        self, tmp_path: Path, minimal_report: GenerativeBenchmarksReport
    ):
        """
        Writing one format to a path whose suffix names the other warns, but writes.

        ## WRITTEN BY AI ##
        """
        handler = GenerativeBenchmarkerSerialized(
            output_path=tmp_path / "report.yaml", format_type="json"
        )
        with pytest.warns(UserWarning, match=r"Writing json to .*report\.yaml$"):
            result_path = await handler.finalize(minimal_report)

        assert json.loads(result_path.read_text())


@pytest.mark.regression
def test_report_round_trips_profile_conclusions(minimal_report):
    """
    Persist and restore what each profile concluded after its run.

    ## WRITTEN BY AI ##
    """
    report = minimal_report
    report.conclusions = [
        {"best_passing_streams": 26, "stop_reason": "converged"},
        {"best_passing_streams": 12, "stop_reason": "max_probes_exhausted"},
    ]
    restored = GenerativeBenchmarksReport.model_validate(report.model_dump())

    assert restored.conclusions == [
        {"best_passing_streams": 26, "stop_reason": "converged"},
        {"best_passing_streams": 12, "stop_reason": "max_probes_exhausted"},
    ]


@pytest.mark.regression
def test_report_without_conclusions_still_validates(minimal_report):
    """
    Restore a report written before the conclusions field existed.

    ## WRITTEN BY AI ##
    """
    payload = minimal_report.model_dump()
    del payload["conclusions"]

    assert GenerativeBenchmarksReport.model_validate(payload).conclusions == []
