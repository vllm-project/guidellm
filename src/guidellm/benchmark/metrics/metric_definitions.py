"""Ephemeral metric computations discovered at benchmark compilation time."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from guidellm.schemas import GenerativeRequestStats
from guidellm.schemas.base.metrics import Metric

__all__ = ["MetricDefinition", "MetricDefinitionFactory"]


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    """Canonical identity and its processing callback, never stored in reports."""

    key: str
    compute: Callable[[], Metric | None]


MetricDefinitionFactory: TypeAlias = Callable[
    [Sequence[GenerativeRequestStats]], Iterable[MetricDefinition]
]
