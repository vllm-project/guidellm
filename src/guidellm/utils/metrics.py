"""Canonical metric names, ordered keys, and mapping identity validation."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING
from urllib.parse import quote, unquote

if TYPE_CHECKING:
    from guidellm.schemas.base.metrics import Metric, MetricFilter

__all__ = [
    "metric_key",
    "validate_metric_identity",
    "validate_metric_key",
    "validate_metric_name",
]

_METRIC_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def validate_metric_name(name: str) -> str:
    """
    Validate a base name independently of its payload.

    :param name: Base metric name
    :return: Validated name
    :raises ValueError: If the name is not dot-separated identifier segments
    """
    if _METRIC_NAME.fullmatch(name) is None:
        raise ValueError(f"Invalid metric name: {name!r}")
    return name


def _metric_key(name: str, filters: Iterable[tuple[str, str]]) -> str:
    validate_metric_name(name)
    suffix = ",".join(
        f"{quote(key, safe='')}={quote(value, safe='')}" for key, value in filters
    )
    return f"{name}[{suffix}]" if suffix else name


def metric_key(name: str, filters: Sequence[MetricFilter] = ()) -> str:
    """
    Build an unambiguous identity, preserving the supplied filter order.

    :param name: Dot-separated base metric name
    :param filters: Ordered dimensions with unescaped string keys and values
    :return: Canonical key usable independently of a payload, including nulls
    :raises ValueError: If the base metric name is invalid
    """
    return _metric_key(name, ((item.key, item.value) for item in filters))


def validate_metric_key(key: str) -> None:
    """
    Validate a canonical identity without requiring a metric payload.

    :param key: Serialized metric identity
    :raises ValueError: If the name, suffix, or UTF-8 escaping is noncanonical
    """
    name, bracket, suffix = key.partition("[")
    filters: list[tuple[str, str]] = []
    if bracket:
        if not suffix.endswith("]") or suffix == "]":
            raise ValueError(f"Invalid metric key: {key!r}")
        for item in suffix[:-1].split(","):
            filter_key, separator, value = item.partition("=")
            if not separator:
                raise ValueError(f"Invalid metric filter in key: {key!r}")
            filters.append(
                (unquote(filter_key, errors="strict"), unquote(value, errors="strict"))
            )
    if _metric_key(name, filters) != key:
        raise ValueError(f"Noncanonical metric key: {key!r}")


def validate_metric_identity(key: str, value: Metric | None) -> None:
    """
    Validate a mapping entry's identity, including present-null entries.

    :param key: Enclosing mapping key
    :param value: Registered payload or an undefined result
    :raises ValueError: If the key is invalid or differs from the envelope identity
    """
    if value is None:
        validate_metric_key(key)
    elif key != metric_key(value.name, value.filters):
        raise ValueError(f"Metric key {key!r} does not match its payload identity")
