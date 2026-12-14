"""
Base Pydantic schema models for GuideLLM operations.

Provides standardized data models and type definitions for generation requests,
responses, timing measurements, and statistics aggregation.
"""

from __future__ import annotations

from .base import (
    BaseModelT,
    ErroredT,
    IncompleteT,
    PydanticClassRegistryMixin,
    RegisterClassT,
    ReloadableBaseModel,
    StandardBaseDict,
    StandardBaseModel,
    StatusBreakdown,
    SuccessfulT,
    TotalT,
    standard_model_config,
)
from .info import RequestInfo, RequestSettings, RequestTimings
from .metrics import (
    DistributionMetric,
    FloatMetric,
    Metric,
    MetricFilter,
)
from .request import (
    GenerationRequest,
    GenerationRequestArguments,
    TurnType,
    UsageMetrics,
)
from .request_stats import GenerativeRequestStats
from .response import GenerationResponse
from .response_metrics import VLLMRequestMetrics, VLLMSpeculativeDecodingMetrics
from .statistics import (
    ConfidenceInterval,
    DistributionSummary,
    FunctionObjT,
    PercentileIntervals,
    Percentiles,
    SampleUncertainty,
    StatusDistributionSummary,
)
from .tool_call import ToolCall, ToolCallFunction

__all__ = [
    "BaseModelT",
    "ConfidenceInterval",
    "DistributionMetric",
    "DistributionSummary",
    "ErroredT",
    "FloatMetric",
    "FunctionObjT",
    "GenerationRequest",
    "GenerationRequestArguments",
    "GenerationResponse",
    "GenerativeRequestStats",
    "IncompleteT",
    "Metric",
    "MetricFilter",
    "PercentileIntervals",
    "Percentiles",
    "PydanticClassRegistryMixin",
    "RegisterClassT",
    "ReloadableBaseModel",
    "RequestInfo",
    "RequestSettings",
    "RequestTimings",
    "SampleUncertainty",
    "StandardBaseDict",
    "StandardBaseModel",
    "StatusBreakdown",
    "StatusDistributionSummary",
    "SuccessfulT",
    "ToolCall",
    "ToolCallFunction",
    "TotalT",
    "TurnType",
    "UsageMetrics",
    "VLLMRequestMetrics",
    "VLLMSpeculativeDecodingMetrics",
    "standard_model_config",
]
