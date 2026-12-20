"""Canonical metric names and ordered mapping identities."""

from __future__ import annotations

import pytest

from guidellm.schemas import FloatMetric, MetricFilter
from guidellm.utils.metrics import (
    metric_key,
    validate_metric_identity,
    validate_metric_key,
)


@pytest.mark.regression
def test_keys_preserve_order_and_escape_arbitrary_strings():
    """Separators and UTF-8 values cannot collide with structured dimensions.

    ## WRITTEN BY AI ##
    """
    filters = [
        MetricFilter(key="a,b", value="=x[%]"),
        MetricFilter(key="λ", value="空 /格"),
    ]
    key = metric_key("example.ratio", filters)
    assert key == "example.ratio[a%2Cb=%3Dx%5B%25%5D,%CE%BB=%E7%A9%BA%20%2F%E6%A0%BC]"
    assert key != metric_key("example.ratio", filters[::-1])
    validate_metric_key(key)
    validate_metric_identity(key, None)
    scalar = FloatMetric(name="example.ratio", units="%", filters=filters, value=0)
    validate_metric_identity(key, scalar)
    with pytest.raises(ValueError, match="does not match"):
        validate_metric_identity(metric_key(scalar.name, filters[::-1]), scalar)
    assert metric_key("example.ratio", [MetricFilter(key="a", value="b,c=d")]) != (
        metric_key(
            "example.ratio",
            [MetricFilter(key="a", value="b"), MetricFilter(key="c", value="d")],
        )
    )
    validate_metric_key(metric_key("example.empty", [MetricFilter(key="", value="")]))


@pytest.mark.sanity
@pytest.mark.parametrize(
    "key",
    [
        "bad-name",
        ".example",
        "example.",
        "example..name",
        "example[]",
        "example[k]",
        "example[k=x",
        "example[k=a=b]",
        "example[k=%ZZ]",
        "example[k=%2c]",
        "example[k=%61]",
        "example[k=%FF]",
        "example[k=a,b]",
        "example[k=x]]",
    ],
)
def test_null_identities_must_also_be_canonical(key):
    """Null results still require well-formed, canonical identities.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValueError):
        validate_metric_identity(key, None)
