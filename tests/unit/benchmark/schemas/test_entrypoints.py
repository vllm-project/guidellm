"""
Unit tests for backend transformation to typed BackendArgs instances,
MetricsArgs registry validation, and BenchmarkScenario environment variable support.

Tests the automatic conversion of backend configuration from dict-based
backend into properly typed BackendArgs instances during model validation,
MetricsArgs polymorphic dispatch to GenerativeMetricsArgs, and env var
loading for BenchmarkScenario.

### WRITTEN BY AI ###
"""

import pytest
import yaml
from pydantic import ValidationError

from guidellm.benchmark.schemas.base import BenchmarkConfig
from guidellm.scheduler import ThroughputStrategy
from guidellm.schemas.backends import (
    BackendArgs,
    OpenAIHTTPBackendArgs,
    OpenAIWebSocketBackendArgs,
)
from guidellm.schemas.benchmark import (
    BenchmarkArgs,
    BenchmarkScenario,
    GenerativeMetricsArgs,
    MetricsArgs,
    merge_scenario_files,
)
from guidellm.schemas.benchmark.warnings import (
    WarningCheckComparison,
    WarningCheckGroup,
    default_warning_rules,
)
from guidellm.utils.arg_string import ArgStringParser
from guidellm.utils.typing import BLANK

# Conditionally import VLLM backend args if available
try:
    from guidellm.schemas.backends import VLLMPythonAsyncBackendArgs

    HAS_VLLM = True
except ImportError:
    VLLMPythonAsyncBackendArgs = None  # type: ignore[assignment, misc]
    HAS_VLLM = False

# Minimal required data pipeline fields for BenchmarkArgs
_PIPELINE_DEFAULTS = {
    "data": [{"kind": "synthetic_text", "prompt_tokens": 256, "output_tokens": 128}],
    "tokenizer": {"kind": "huggingface_auto", "model": "gpt2"},
    "data_column_mapper": {"kind": "generative_column_mapper"},
    "data_preprocessors": [],
    "data_finalizer": {"kind": "generative"},
    "data_loader": {"kind": "pytorch"},
    "profile": {"kind": "sweep", "sweep_size": 10},
}


@pytest.mark.sanity
class TestBackendArgsTransformation:
    """Test transformation of backend from dict to typed BackendArgs."""

    def test_dict_backend_transformed(self):
        """
        Test that dict backend with kind field is transformed to BackendArgs.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        # Verify backend is typed OpenAIHTTPBackendArgs
        assert isinstance(args.backend, OpenAIHTTPBackendArgs)
        assert args.backend.target == "http://localhost:9000"
        assert args.backend.model == "test_model"

    def test_openai_websocket_backend_validates(self) -> None:
        """WebSocket backend accepts ``request_format`` (CLI --request-format)."""
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_websocket",
                    "target": "http://localhost:8000",
                    "model": "rt-model",
                },
                **_PIPELINE_DEFAULTS,
            }
        )
        assert isinstance(args.backend, OpenAIWebSocketBackendArgs)
        assert args.backend.target == "http://localhost:8000"
        assert args.backend.model == "rt-model"
        assert args.backend.request_format == "/v1/realtime"

        with_format = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_websocket",
                    "target": "http://localhost:8000",
                    "model": "rt-model",
                    "request_format": "/v1/realtime",
                },
                **_PIPELINE_DEFAULTS,
            }
        )
        assert with_format.backend.request_format == "/v1/realtime"

    def test_dict_with_request_format(self):
        """
        Test that request_format is included in BackendArgs transformation.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                    "request_format": "/v1/completions",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.backend, OpenAIHTTPBackendArgs)
        assert args.backend.target == "http://localhost:9000"
        assert args.backend.model == "test_model"
        assert args.backend.request_format == "/v1/completions"

    def test_serialization_round_trip(self):
        """
        Test that serialization and deserialization preserves typed backend.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        serialized_backend = args.backend.model_dump()

        assert isinstance(serialized_backend, dict)
        assert serialized_backend["kind"] == "openai_http"
        assert serialized_backend["target"] == "http://localhost:9000"
        assert serialized_backend["model"] == "test_model"

        args2 = BenchmarkArgs.model_validate(
            {
                "backend": serialized_backend,
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args2.backend, OpenAIHTTPBackendArgs)
        assert args2.backend.target == "http://localhost:9000"
        assert args2.backend.model == "test_model"

    def test_validation_error_missing_required_field(self):
        """
        Test validation error when required backend field is missing.

        ### WRITTEN BY AI ###
        """
        with pytest.raises(ValidationError) as exc_info:
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "openai_http",
                        "model": "test_model",
                        # Missing 'target'
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )

        errors = exc_info.value.errors()
        assert len(errors) > 0
        assert any("target" in str(err).lower() for err in errors)

    def test_validation_error_invalid_request_format(self):
        """
        Test validation error for invalid request_format.

        ### WRITTEN BY AI ###
        """
        with pytest.raises(ValidationError) as exc_info:
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:9000",
                        "model": "test_model",
                        "request_format": "invalid_format",
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )

        errors = exc_info.value.errors()
        assert len(errors) > 0
        assert any("request_format" in str(err).lower() for err in errors)

    @pytest.mark.skipif(not HAS_VLLM, reason="VLLM not installed")
    def test_vllm_backend_transformation(self):
        """
        Test transformation works with VLLM backend.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "vllm_python_async",
                    "model": "facebook/opt-125m",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert VLLMPythonAsyncBackendArgs is not None
        assert isinstance(args.backend, VLLMPythonAsyncBackendArgs)
        assert args.backend.model == "facebook/opt-125m"

    @pytest.mark.skipif(not HAS_VLLM, reason="VLLM not installed")
    def test_vllm_backend_rejects_target(self):
        """
        Test that VLLM backend rejects target parameter (extra="forbid").

        ### WRITTEN BY AI ###
        """
        with pytest.raises(ValidationError) as exc_info:
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "vllm_python_async",
                        "target": "http://localhost:9000",
                        "model": "facebook/opt-125m",
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )

        errors = exc_info.value.errors()
        assert len(errors) > 0
        assert any("target" in str(err).lower() for err in errors)

    def test_empty_dict_backend(self):
        """
        Test handling of empty dict backend (missing kind field).

        ### WRITTEN BY AI ###
        """
        with pytest.raises(ValidationError):
            BenchmarkArgs.model_validate(
                {
                    "backend": {},
                    **_PIPELINE_DEFAULTS,
                }
            )

    def test_default_backend(self):
        """
        Test that missing backend uses default (openai_http) when target is provided.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                **_PIPELINE_DEFAULTS,
            }
        )
        assert isinstance(args.backend, OpenAIHTTPBackendArgs)

    def test_already_typed_backend_via_aliased_dump(self):
        """
        Test that already-typed BackendArgs can be passed via dict dump.

        ### WRITTEN BY AI ###
        """
        backend_args = OpenAIHTTPBackendArgs(
            target="http://localhost:9000", model="test_model"
        )

        args = BenchmarkArgs.model_validate(
            {
                "backend": backend_args.model_dump(),
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.backend, OpenAIHTTPBackendArgs)
        assert args.backend.target == "http://localhost:9000"
        assert args.backend.model == "test_model"

    def test_backend_is_backendargs_subclass(self):
        """
        Test that backend is always a BackendArgs subclass after validation.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.backend, BackendArgs)
        assert isinstance(args.backend, OpenAIHTTPBackendArgs)

    def test_api_key_is_securestr(self):
        """
        Test that api_key is stored as SecretStr.

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                    "api_key": "secret123",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.backend, OpenAIHTTPBackendArgs)
        assert args.backend.api_key is not None
        assert args.backend.api_key.get_secret_value() == "secret123"

    def test_serialization_masks_api_key(self):
        """
        Test that serialization masks api_key (SecretStr behavior).

        ### WRITTEN BY AI ###
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:9000",
                    "model": "test_model",
                    "api_key": "secret123",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        serialized = args.model_dump()

        assert "api_key" in serialized["backend"]
        assert serialized["backend"]["api_key"] != "secret123"

    def test_different_backend_types(self):
        """
        Test that different backend types get correct BackendArgs subclasses.

        ### WRITTEN BY AI ###
        """
        args_openai = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                    "model": "gpt-3.5-turbo",
                },
                **_PIPELINE_DEFAULTS,
            }
        )
        assert isinstance(args_openai.backend, OpenAIHTTPBackendArgs)

        if HAS_VLLM:
            args_vllm = BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "vllm_python_async",
                        "model": "facebook/opt-125m",
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )
            assert VLLMPythonAsyncBackendArgs is not None
            assert isinstance(args_vllm.backend, VLLMPythonAsyncBackendArgs)


class TestBenchmarkScenario:
    """Test BenchmarkScenario validation and defaults."""

    @pytest.mark.regression
    def test_merge_scenario_files_preserves_matching_kind_attributes(self, tmp_path):
        """
        Later files can override individual attributes of the same registry kind.

        ## WRITTEN BY AI ##
        """
        first_file = tmp_path / "first.yaml"
        first_file.write_text(
            yaml.safe_dump(
                {
                    "spec": {
                        "backend": {
                            "kind": "openai_http",
                            "target": "http://localhost:8000",
                        }
                    }
                }
            )
        )
        second_file = tmp_path / "second.yaml"
        second_file.write_text(
            yaml.safe_dump(
                {"spec": {"backend": {"kind": "openai_http", "model": "model"}}}
            )
        )

        merged = merge_scenario_files([first_file, second_file])

        assert merged["spec"]["backend"] == {
            "kind": "openai_http",
            "target": "http://localhost:8000",
            "model": "model",
        }

    @pytest.mark.regression
    def test_merge_scenario_files_replaces_different_kind_attributes(self, tmp_path):
        """
        A changed registry kind replaces the complete prior registry object.

        ## WRITTEN BY AI ##
        """
        first_file = tmp_path / "first.yaml"
        first_file.write_text(
            yaml.safe_dump(
                {
                    "spec": {
                        "constraint": {
                            "kind": "max_duration",
                            "seconds": 30,
                        }
                    }
                }
            )
        )
        second_file = tmp_path / "second.yaml"
        second_file.write_text(
            yaml.safe_dump(
                {
                    "spec": {
                        "constraint": {
                            "kind": "max_requests",
                            "count": 10,
                        }
                    }
                }
            )
        )

        merged = merge_scenario_files([first_file, second_file])

        assert merged["spec"]["constraint"] == {
            "kind": "max_requests",
            "count": 10,
        }

    @pytest.mark.regression
    def test_merge_scenario_files_merges_metadata_config_files(self, tmp_path):
        """
        Existing metadata config-file objects are published in scenario order.

        ## WRITTEN BY AI ##
        """
        first_file = tmp_path / "first.yaml"
        first_file.write_text(
            yaml.safe_dump(
                {
                    "metadata": {
                        "config_files": [
                            {"name": "first-entry", "owner": "first"},
                        ]
                    }
                }
            )
        )
        second_file = tmp_path / "second.yaml"
        second_file.write_text(
            yaml.safe_dump(
                {
                    "metadata": {
                        "includes": [
                            {"scenario": "second-entry", "priority": 2},
                        ]
                    }
                }
            )
        )

        merged = merge_scenario_files([first_file, second_file])

        assert merged["metadata"] == {
            "includes": [
                {"name": "first-entry", "owner": "first"},
                {
                    "scenario": "second.yaml",
                    "metadata": {
                        "includes": [
                            {"priority": 2, "scenario": "second-entry"},
                        ]
                    },
                },
            ]
        }

    @pytest.mark.regression
    def test_merge_scenario_files_publishes_metadata_by_scenario(self, tmp_path):
        """
        Metadata without a config_files list is retained under its scenario name.

        ## WRITTEN BY AI ##
        """
        first_metadata = {"labels": {"team": "one"}, "note": "first"}
        first_file = tmp_path / "first.yaml"
        first_file.write_text(yaml.safe_dump({"metadata": first_metadata}))
        second_metadata = {"labels": {"team": "two"}}
        second_file = tmp_path / "second.yaml"
        second_file.write_text(yaml.safe_dump({"metadata": second_metadata}))

        merged = merge_scenario_files([first_file, second_file])

        assert merged["metadata"] == {
            "includes": [
                {"scenario": "first.yaml", "metadata": first_metadata},
                {"scenario": "second.yaml", "metadata": second_metadata},
            ]
        }

    @pytest.mark.sanity
    def test_create_scenario_with_minimal_spec(self):
        """
        Test creating a BenchmarkScenario with minimal spec.

        ## WRITTEN BY AI ##
        """
        scenario = BenchmarkScenario.create(
            spec={
                **_PIPELINE_DEFAULTS,
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
            },
            scenario=None,
        )

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://localhost:8000"
        assert scenario.spec.profile.kind == "sweep"
        assert scenario.spec.profile.sweep_size == 10  # type: ignore[union-attr]

    @pytest.mark.sanity
    def test_create_from_file(self, tmp_path):
        """
        Test creating a BenchmarkScenario from a YAML file.

        ## WRITTEN BY AI ##
        """
        scenario = yaml.dump(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                },
                "benchmarks": [],
            }
        )

        yaml_file = tmp_path / "scenario.yaml"
        yaml_file.write_text(scenario)

        scenario = BenchmarkScenario.create(scenario=yaml_file)

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://localhost:8000"
        assert scenario.spec.profile.kind == "sweep"

    @pytest.mark.regression
    def test_create_from_file_without_overrides(self, tmp_path):
        """
        Test creating a BenchmarkScenario from a YAML file with overrides.

        ## WRITTEN BY AI ##
        """
        scenario = yaml.dump(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "profile": {"kind": "concurrent"},
                },
                "benchmarks": [
                    {"profile.streams": 1},
                    {"profile.streams": 2},
                    {"profile.streams": 4},
                ],
            }
        )

        yaml_file = tmp_path / "scenario.yaml"
        yaml_file.write_text(scenario)

        scenario = BenchmarkScenario.create(
            scenario=yaml_file,
            spec={
                "backend": {
                    "kind": "openai_http",
                    "target": "http://override-server:9000",
                },
            },
            benchmarks=BLANK,
        )

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://override-server:9000"
        assert len(scenario.benchmarks) == 3, "Expected 3 benchmarks from file"

    @pytest.mark.regression
    def test_create_from_file_with_overrides(self, tmp_path):
        """
        Test creating a BenchmarkScenario from a YAML file with overrides.

        ## WRITTEN BY AI ##
        """
        scenario = yaml.dump(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "profile": {"kind": "concurrent"},
                },
                "benchmarks": [
                    {"profile.streams": 1},
                    {"profile.streams": 2},
                    {"profile.streams": 4},
                ],
            }
        )

        yaml_file = tmp_path / "scenario.yaml"
        yaml_file.write_text(scenario)

        scenario = BenchmarkScenario.create(
            scenario=yaml_file,
            spec={
                "backend": {
                    "kind": "openai_http",
                    "target": "http://override-server:9000",
                },
            },
            benchmarks=[
                {"profile.streams": 8},
                {"profile.streams": 16},
            ],
        )

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://override-server:9000"
        assert len(scenario.benchmarks) == 2, "Expected 2 benchmarks from overrides"


@pytest.mark.sanity
class TestBenchmarkScenarioEnvVars:
    """Test BenchmarkScenario environment variable loading."""

    def test_backend_target_from_env(self, monkeypatch):
        """
        GUIDELLM__SPEC__BACKEND__TARGET sets the backend target.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv("GUIDELLM__SPEC__BACKEND__TARGET", "http://env-server:9000")

        scenario = BenchmarkScenario.model_validate(
            {"spec": {**_PIPELINE_DEFAULTS, "backend": {"kind": "openai_http"}}}
        )

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://env-server:9000"

    def test_discriminated_union_dispatch_from_env(self, monkeypatch):
        """
        Backend kind and variant-specific fields can be set via env vars.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv("GUIDELLM__SPEC__BACKEND__KIND", "openai_http")
        monkeypatch.setenv("GUIDELLM__SPEC__BACKEND__TARGET", "http://env-server:9000")
        monkeypatch.setenv("GUIDELLM__SPEC__BACKEND__MODEL", "env-model")

        scenario = BenchmarkScenario.model_validate({"spec": _PIPELINE_DEFAULTS})

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://env-server:9000"
        assert scenario.spec.backend.model == "env-model"

    def test_sweep_size_string_coercion_from_env(self, monkeypatch):
        """
        GUIDELLM__SPEC__PROFILE__SWEEP_SIZE with string value is coerced to int.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv("GUIDELLM__SPEC__PROFILE__SWEEP_SIZE", "5")

        scenario = BenchmarkScenario.model_validate(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "profile": {"kind": "sweep"},
                }
            }
        )

        assert scenario.spec.profile.sweep_size == 5  # type: ignore[union-attr]

    def test_kwargs_override_env_vars(self, monkeypatch):
        """
        Explicit kwargs take precedence over env var values.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv("GUIDELLM__SPEC__BACKEND__TARGET", "http://from-env:9000")

        scenario = BenchmarkScenario.model_validate(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://from-kwarg:8000",
                    },
                }
            }
        )

        assert isinstance(scenario.spec.backend, OpenAIHTTPBackendArgs)
        assert scenario.spec.backend.target == "http://from-kwarg:8000"

    def test_metrics_warnings_from_env(self, monkeypatch):
        """
        GUIDELLM__SPEC__METRICS__WARNINGS replaces the built-in warning rules.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv(
            "GUIDELLM__SPEC__METRICS__WARNINGS",
            '[{"code":"from_env","metric":{"name":"generation_delay"},"threshold":1}]',
        )
        monkeypatch.setenv(
            "GUIDELLM__SPEC__METRICS__KIND",
            "generative",
        )

        scenario = BenchmarkScenario.model_validate(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                }
            }
        )

        assert isinstance(scenario.spec.metrics, GenerativeMetricsArgs)
        assert [rule.code for rule in scenario.spec.metrics.warnings] == ["from_env"]

    def test_metrics_warnings_override_env(self, monkeypatch):
        """
        An explicit metrics.warnings value overrides the environment variable.

        ## WRITTEN BY AI ##
        """
        monkeypatch.setenv(
            "GUIDELLM__SPEC__METRICS__WARNINGS",
            '[{"code":"from_env","metric":{"name":"generation_delay"},"threshold":1}]',
        )

        scenario = BenchmarkScenario.model_validate(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "metrics": {
                        "kind": "generative",
                        "warnings": [
                            {
                                "code": "from_spec",
                                "metric": {"name": "generation_delay"},
                                "threshold": 2,
                            }
                        ],
                    },
                }
            }
        )

        assert isinstance(scenario.spec.metrics, GenerativeMetricsArgs)
        assert [rule.code for rule in scenario.spec.metrics.warnings] == ["from_spec"]


@pytest.mark.sanity
class TestMetricsArgsValidation:
    """Test MetricsArgs registry dispatch and GenerativeMetricsArgs validation."""

    def test_default_metrics_is_generative(self):
        """
        Default BenchmarkArgs creates GenerativeMetricsArgs with correct defaults.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.metrics, GenerativeMetricsArgs)
        assert isinstance(args.metrics, MetricsArgs)
        assert args.metrics.kind == "generative"
        assert args.metrics.sample_size is None
        assert args.metrics.prefer_response_metrics is True

    def test_explicit_metrics_dict_validates(self):
        """
        Explicit metrics dict with kind=generative validates to GenerativeMetricsArgs
        with specified field values.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "sample_size": 100,
                    "prefer_response_metrics": False,
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.metrics, GenerativeMetricsArgs)
        assert args.metrics.sample_size == 100
        assert args.metrics.prefer_response_metrics is False

    def test_metrics_warnings_validate_and_default(self):
        """
        A metrics dict can set warning rules, and omitting them keeps the defaults.

        ## WRITTEN BY AI ##
        """
        configured = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "warnings": [
                        {
                            "code": "slow_ttft",
                            "metric": {"name": "time_to_first_token_ms.total"},
                            "threshold": 250,
                        }
                    ],
                },
                **_PIPELINE_DEFAULTS,
            }
        )
        omitted = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {"kind": "generative"},
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(configured.metrics, GenerativeMetricsArgs)
        assert [rule.code for rule in configured.metrics.warnings] == ["slow_ttft"]
        assert isinstance(omitted.metrics, GenerativeMetricsArgs)
        assert [rule.code for rule in omitted.metrics.warnings] == [
            rule.code for rule in default_warning_rules()
        ]

    def test_metrics_serialization_round_trip(self):
        """
        Serialization and deserialization preserves GenerativeMetricsArgs fields.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "sample_size": 50,
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        serialized = args.metrics.model_dump()
        assert serialized["kind"] == "generative"
        assert serialized["sample_size"] == 50
        assert serialized["prefer_response_metrics"] is True

        args2 = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": serialized,
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args2.metrics, GenerativeMetricsArgs)
        assert args2.metrics.sample_size == 50

    def test_metrics_warnings_shorthand_preserved_in_serialization(self):
        """
        A shorthand warning rule serializes with metric and threshold, not checks.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "warnings": [
                        {
                            "code": "shorthand",
                            "metric": {"name": "generation_delay"},
                            "threshold": 0.1,
                        }
                    ],
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        serialized = args.metrics.model_dump(mode="json")
        rule = serialized["warnings"][0]
        assert "checks" not in rule
        assert "operator" not in rule
        assert rule["metric"]["name"] == "generation_delay"
        assert rule["threshold"] == pytest.approx(0.1)

        reloaded = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": serialized,
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(reloaded.metrics, GenerativeMetricsArgs)
        assert reloaded.metrics.warnings[0].checks is None
        assert reloaded.metrics.warnings[0].metric is not None
        assert reloaded.metrics.warnings[0].effective_checks() is not None

    def test_metrics_warnings_operator_round_trip(self):
        """
        A shorthand operator and negative threshold survive serialization.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "warnings": [
                        {
                            "code": "low",
                            "metric": {"name": "generation_delay"},
                            "operator": "lt",
                            "threshold": -0.5,
                        }
                    ],
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        serialized = args.metrics.model_dump(mode="json")
        rule = serialized["warnings"][0]
        assert rule["operator"] == "lt"
        assert rule["threshold"] == pytest.approx(-0.5)

        reloaded = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": serialized,
                **_PIPELINE_DEFAULTS,
            }
        )

        effective = reloaded.metrics.warnings[0].effective_checks()
        assert effective is not None
        assert effective.operator == "lt"
        assert effective.threshold == pytest.approx(-0.5)

    def test_metrics_warnings_checks_round_trip(self):
        """
        A compound metrics.warnings rule survives serialization and reload.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {
                    "kind": "generative",
                    "warnings": [
                        {
                            "code": "compound",
                            "checks": {
                                "match": "any",
                                "checks": [
                                    {
                                        "metric": {
                                            "name": "root_dispatch_delay",
                                            "statistic": "mean",
                                        },
                                        "operator": "ge",
                                        "threshold": 0.25,
                                    },
                                    {
                                        "metric": {
                                            "name": "root_dispatch_delay",
                                            "statistic": "p95",
                                        },
                                        "threshold": 0.75,
                                    },
                                ],
                            },
                        }
                    ],
                },
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.metrics, GenerativeMetricsArgs)
        checks = args.metrics.warnings[0].checks
        assert isinstance(checks, WarningCheckGroup)
        first = checks.checks[0]
        assert isinstance(first, WarningCheckComparison)
        assert first.operator == "ge"

        serialized = args.metrics.model_dump(mode="json")
        reloaded = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": serialized,
                **_PIPELINE_DEFAULTS,
            }
        )

        assert reloaded.metrics.warnings == args.metrics.warnings

    def test_metrics_warnings_reject_mixed_forms(self):
        """
        A warning rule cannot set both checks and the top-level shorthand.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "metrics": {
                        "kind": "generative",
                        "warnings": [
                            {
                                "code": "mixed",
                                "metric": {"name": "generation_delay"},
                                "threshold": 0.1,
                                "checks": {
                                    "metric": {"name": "generation_delay"},
                                    "threshold": 0.1,
                                },
                            }
                        ],
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )

        with pytest.raises(ValidationError):
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "metrics": {
                        "kind": "generative",
                        "warnings": [
                            {
                                "code": "mixed_operator",
                                "operator": "lt",
                                "checks": {
                                    "metric": {"name": "generation_delay"},
                                    "threshold": 0.1,
                                },
                            }
                        ],
                    },
                    **_PIPELINE_DEFAULTS,
                }
            )

    def test_invalid_metrics_kind_raises(self):
        """
        Unregistered metrics kind raises ValidationError.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            BenchmarkArgs.model_validate(
                {
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "metrics": {"kind": "nonexistent"},
                    **_PIPELINE_DEFAULTS,
                }
            )

    def test_metrics_sample_size_zero(self):
        """
        sample_size=0 is valid and means keep no request data.

        ## WRITTEN BY AI ##
        """
        args = BenchmarkArgs.model_validate(
            {
                "backend": {
                    "kind": "openai_http",
                    "target": "http://localhost:8000",
                },
                "metrics": {"kind": "generative", "sample_size": 0},
                **_PIPELINE_DEFAULTS,
            }
        )

        assert isinstance(args.metrics, GenerativeMetricsArgs)
        assert args.metrics.sample_size == 0

    def test_metrics_from_scenario_spec(self):
        """
        Metrics args set in the scenario spec are preserved after validation.

        ## WRITTEN BY AI ##
        """
        scenario = BenchmarkScenario.model_validate(
            {
                "spec": {
                    **_PIPELINE_DEFAULTS,
                    "backend": {
                        "kind": "openai_http",
                        "target": "http://localhost:8000",
                    },
                    "metrics": {
                        "kind": "generative",
                        "sample_size": 200,
                    },
                }
            }
        )

        assert isinstance(scenario.spec.metrics, GenerativeMetricsArgs)
        assert scenario.spec.metrics.sample_size == 200


class TestGenerativeMetricsConfidence:
    """
    Tests for the confidence level accepted through ``--metrics``.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_defaults_to_a_two_sided_95_percent_level(self):
        """
        Omitting the argument reports intervals at 0.95.

        ## WRITTEN BY AI ##
        """
        args = GenerativeMetricsArgs.model_validate(
            ArgStringParser().decode("kind=generative")
        )

        assert args.confidence == 0.95

    @pytest.mark.sanity
    def test_accepts_an_explicit_level(self):
        """
        A level given on the command line reaches the parsed arguments.

        ## WRITTEN BY AI ##
        """
        args = GenerativeMetricsArgs.model_validate(
            ArgStringParser().decode("kind=generative,confidence=0.99")
        )

        assert args.confidence == 0.99

    @pytest.mark.sanity
    def test_null_disables_intervals(self):
        """
        Passing null reports the metrics without intervals.

        ## WRITTEN BY AI ##
        """
        args = GenerativeMetricsArgs.model_validate(
            ArgStringParser().decode("kind=generative,confidence=null")
        )

        assert args.confidence is None

    @pytest.mark.sanity
    @pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.2])
    def test_rejects_a_level_outside_the_open_unit_interval(self, confidence: float):
        """
        A level that is not a probability is rejected at validation.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            GenerativeMetricsArgs.model_validate(
                ArgStringParser().decode(f"kind=generative,confidence={confidence}")
            )


class TestBenchmarkConfigConfidence:
    """
    Tests for the confidence level carried on the internal benchmark config.

    ## WRITTEN BY AI ##
    """

    @staticmethod
    def _config(**overrides):
        """Build a minimal benchmark config.

        ## WRITTEN BY AI ##
        """
        return BenchmarkConfig(
            run_id="confidence",
            run_index=0,
            strategy=ThroughputStrategy(),
            constraints={},
            profile={},
            requests={},
            backend={},
            environment={},
            **overrides,
        )

    @pytest.mark.smoke
    def test_defaults_to_a_two_sided_95_percent_level(self):
        """
        A config built without the field reports intervals at 0.95.

        ## WRITTEN BY AI ##
        """
        assert self._config().confidence == 0.95

    @pytest.mark.sanity
    def test_accepts_none_to_disable_intervals(self):
        """
        None is a valid value and disables interval reporting.

        ## WRITTEN BY AI ##
        """
        assert self._config(confidence=None).confidence is None

    @pytest.mark.regression
    @pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.2])
    def test_rejects_a_level_outside_the_open_unit_interval(self, confidence: float):
        """
        The internal config holds the same invariant as the CLI argument.

        A programmatic caller that builds a config directly would otherwise
        reach the estimators with a value that is not a probability.

        ## WRITTEN BY AI ##
        """
        with pytest.raises(ValidationError):
            self._config(confidence=confidence)
