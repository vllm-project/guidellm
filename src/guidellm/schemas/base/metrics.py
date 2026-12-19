"""Registry-backed report metric payloads and their ordered dimensions.

All payload kinds register in this module before consumers construct schemas
using ``Metric``. Runtime metric names and filters do not require registration.
"""

from __future__ import annotations

from abc import ABC
from collections.abc import Sequence
from typing import Annotated, ClassVar, Literal, NamedTuple

from pydantic import AfterValidator, Field, FiniteFloat, StrictStr

from guidellm.schemas.base.base import (
    PydanticClassRegistryMixin,
    standard_model_config,
)
from guidellm.schemas.base.statistics import DistributionSummary
from guidellm.utils.metrics import validate_metric_name

__all__ = [
    "DistributionMetric",
    "FloatMetric",
    "Metric",
    "MetricFilter",
]


class MetricFilter(NamedTuple):
    """One ordered dimension of a metric's identity."""

    key: StrictStr
    value: StrictStr


class Metric(PydanticClassRegistryMixin["Metric"], ABC):
    """Common envelope for registered report payload kinds."""

    model_config = standard_model_config()
    schema_discriminator: ClassVar[str] = "kind"

    name: Annotated[str, AfterValidator(validate_metric_name)] = Field(
        description="Dot-separated base metric name without filters"
    )
    kind: str = Field(description="Registered payload kind")
    units: str = Field(description="Numeric units of the measurement")
    filters: list[MetricFilter] = Field(description="Ordered variant identity")

    @classmethod
    def __pydantic_schema_base_type__(cls) -> type[Metric]:
        """
        :return: Registry root, including while the root class is being defined
        """
        if cls.__name__ == "Metric":
            return cls
        return Metric


@Metric.register("float")
class FloatMetric(Metric):
    """A measured finite scalar; undefined results use a null mapping entry."""

    kind: Literal["float"] = "float"
    value: FiniteFloat


@Metric.register("distribution")
class DistributionMetric(DistributionSummary, Metric):
    """A metric envelope with the existing flat statistical summary fields."""

    kind: Literal["distribution"] = "distribution"

    @classmethod
    def from_summary(
        cls,
        summary: DistributionSummary,
        *,
        name: str,
        units: str,
        filters: Sequence[MetricFilter],
    ) -> DistributionMetric:
        """
        Wrap existing statistics without changing their calculation.

        The inherited statistical factories return ``DistributionSummary``, so
        producers must use this explicit wrapper to attach the metric envelope.

        :param summary: Already computed statistics
        :param name: Base metric name
        :param units: Numeric units
        :param filters: Ordered variant identity
        :return: Registered distribution payload
        """
        return cls(
            name=name, units=units, filters=list(filters), **summary.model_dump()
        )
