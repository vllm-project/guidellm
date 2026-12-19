"""
Pydantic schema models for GuideLLM operations.

Provides standardized data models and type definitions for generation requests,
responses, timing measurements, and statistics aggregation. These schemas ensure
type safety and consistent data handling across the benchmarking pipeline,
from request submission through backend processing to results compilation.
"""

from __future__ import annotations

from guidellm.schemas.base import (
    BaseModelT,
    ConfidenceInterval,
    DistributionMetric,
    DistributionSummary,
    ErroredT,
    FloatMetric,
    FunctionObjT,
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    GenerativeRequestStats,
    IncompleteT,
    Metric,
    MetricFilter,
    PercentileIntervals,
    Percentiles,
    PydanticClassRegistryMixin,
    RegisterClassT,
    ReloadableBaseModel,
    RequestInfo,
    RequestSettings,
    RequestTimings,
    SampleUncertainty,
    StandardBaseDict,
    StandardBaseModel,
    StatusBreakdown,
    StatusDistributionSummary,
    SuccessfulT,
    ToolCall,
    ToolCallFunction,
    TotalT,
    TurnType,
    UsageMetrics,
    VLLMRequestMetrics,
    VLLMSpeculativeDecodingMetrics,
    standard_model_config,
)
from guidellm.schemas.conversation import (
    BranchDistribution,
    ConversationEdge,
    ConversationGraph,
    ConversationNode,
    ConversationT,
    DatasetIterT,
    HistoryContext,
)
from guidellm.schemas.conversation.generative import (
    GenerativeConversationGraph,
    GenerativeConversationNode,
)

__all__ = [
    "BaseModelT",
    "BranchDistribution",
    "ConfidenceInterval",
    "ConversationEdge",
    "ConversationGraph",
    "ConversationNode",
    "ConversationT",
    "DatasetIterT",
    "DistributionMetric",
    "DistributionSummary",
    "ErroredT",
    "FloatMetric",
    "FunctionObjT",
    "GenerationRequest",
    "GenerationRequestArguments",
    "GenerationResponse",
    "GenerativeConversationGraph",
    "GenerativeConversationNode",
    "GenerativeRequestStats",
    "HistoryContext",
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

# Import plugin modules that mirror this package, e.g. `<plugin>.schemas`.
# Kept last so plugins can import anything this package defines.
from guidellm.utils.plugins import load_plugin_submodules

load_plugin_submodules(__name__)
