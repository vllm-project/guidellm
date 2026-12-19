"""Server-side metrics independent of the response parser."""

from __future__ import annotations

import pytest

from guidellm.mock_server.metrics import build_request_metrics
from guidellm.schemas.mock_server import MockServerConfig


@pytest.mark.smoke
def test_disabled():
    """
    Omit metrics by default.

    ## WRITTEN BY AI ##
    """
    assert build_request_metrics(MockServerConfig(), 10, 2, 9, True) is None


@pytest.mark.smoke
@pytest.mark.parametrize("level", ["summary", "detailed"])
def test_speculative_decoding(level):
    """
    Limit the final step to the remaining output budget.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(per_request_spec_decode_metrics=level)
    expected = {
        "mean_acceptance_length": 2.25,
        "draft_acceptance_rate": 5 / 12,
        "acceptance_histogram": [1, 2, 0, 1],
        "num_spec_steps": 4,
        "num_accepted_draft_tokens": 5,
        "num_draft_tokens": 12,
        "num_spec_tokens": 3,
        "num_verified_draft_tokens": 12,
    }
    if level == "detailed":
        expected.update(
            per_step_accepted=[0, 1, 3, 1],
            per_step_drafted=[3] * 4,
            per_step_verified=[3] * 4,
        )
    assert build_request_metrics(config, 10, 2, 9, False) == {
        "speculative_decoding": expected
    }


@pytest.mark.sanity
@pytest.mark.parametrize("tokens", [0, 1, 2])
def test_short_outputs(tokens):
    """
    No step before token two, which is a bonus token.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(
        per_request_spec_decode_metrics="detailed", spec_acceptance=[3]
    )
    spec = build_request_metrics(config, tokens, 1, 0, True)["speculative_decoding"]
    steps = int(tokens == 2)
    assert spec["num_spec_steps"] == steps
    assert spec["num_accepted_draft_tokens"] == 0
    assert spec["num_draft_tokens"] == spec["num_verified_draft_tokens"] == 3 * steps
    assert spec["mean_acceptance_length"] == 1.0
    assert spec["draft_acceptance_rate"] == 0.0
    assert spec["acceptance_histogram"] == [steps, 0, 0, 0]
    if steps:
        assert spec["per_step_accepted"] == [0]
    else:
        assert not any(key.startswith("per_step_") for key in spec)


@pytest.mark.regression
def test_pattern_repeats_and_clamps():
    """
    Repeat the pattern and cap acceptance at the draft size.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(
        per_request_spec_decode_metrics="detailed",
        num_speculative_tokens=2,
        spec_acceptance=[8, 0],
    )
    spec = build_request_metrics(config, 9, 1, 0, True)["speculative_decoding"]
    assert spec["per_step_accepted"] == [2, 0, 2, 0]
    assert spec["acceptance_histogram"] == [2, 0, 2]


@pytest.mark.sanity
@pytest.mark.parametrize("k", [1, 3, 5])
@pytest.mark.parametrize("pattern", [[0], [8], [0, 1, 3, 2]])
def test_token_accounting(k, pattern):
    """
    Account for prefill, bonus and accepted tokens.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(
        per_request_spec_decode_metrics="summary",
        num_speculative_tokens=k,
        spec_acceptance=pattern,
    )
    for tokens in range(1, 100):
        spec = build_request_metrics(config, tokens, 1, 0, False)[
            "speculative_decoding"
        ]
        steps = spec["num_spec_steps"]
        assert tokens == 1 + steps + spec["num_accepted_draft_tokens"]
        assert spec["num_draft_tokens"] == k * steps
        assert sum(spec["acceptance_histogram"]) == steps


@pytest.mark.sanity
@pytest.mark.parametrize(
    ("tokens", "ttft", "generation", "streamed", "mean_itl", "rate"),
    [
        (0, 5, 0, False, None, None),
        (1, 5, 0, True, None, 200),
        (2, 0, 0, True, 0, None),
        (4, 5, 15, True, 5, 200),
        (4, 5, 15, False, 5, 200),
    ],
)
def test_timing(tokens, ttft, generation, streamed, mean_itl, rate):
    """
    Report sampled timings and handle undefined rates.

    ## WRITTEN BY AI ##
    """
    config = MockServerConfig(enable_per_request_metrics=True)
    assert build_request_metrics(config, tokens, ttft, generation, streamed) == {
        "time_to_first_token_ms": ttft if tokens else None,
        "time_to_first_content_token_ms": ttft if streamed else None,
        "generation_time_ms": generation if tokens else None,
        "queue_time_ms": 0.0,
        "mean_itl_ms": mean_itl,
        "tokens_per_second": rate,
    }
