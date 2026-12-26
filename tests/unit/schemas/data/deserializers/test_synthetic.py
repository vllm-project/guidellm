"""Unit tests for synthetic text data argument validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from guidellm.schemas.data import BranchSpec, SyntheticTextDataArgs


@pytest.mark.regression
@pytest.mark.parametrize(
    "kwargs",
    [
        {"prompt_tokens_min": 100, "prompt_tokens_max": 10},
        {"output_tokens": 16, "output_tokens_min": 100, "output_tokens_max": 10},
        {
            "first_prompt_tokens": 16,
            "first_prompt_tokens_min": 100,
            "first_prompt_tokens_max": 10,
        },
        {
            "first_output_tokens": 16,
            "first_output_tokens_min": 100,
            "first_output_tokens_max": 10,
        },
        {"delay": 3.0, "delay_min": 5.0, "delay_max": 1.0},
        {
            "tool_response_tokens": 16,
            "tool_response_tokens_min": 100,
            "tool_response_tokens_max": 10,
        },
    ],
)
def test_synthetic_text_rejects_min_greater_than_max(kwargs: dict) -> None:
    """
    Reject every min/max pair where min exceeds max at config time.

    Without this check the failure is deferred to data generation, where
    the sampler either crashes in randrange or silently clamps every
    sample to min.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError, match="_min must be <= .*_max"):
        SyntheticTextDataArgs(prompt_tokens=16, **kwargs)


@pytest.mark.regression
@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "first_prompt_tokens": 16,
            "first_prompt_tokens_min": 100,
            "first_prompt_tokens_max": 10,
        },
        {
            "first_output_tokens": 16,
            "first_output_tokens_min": 100,
            "first_output_tokens_max": 10,
        },
    ],
)
def test_branch_spec_rejects_min_greater_than_max(kwargs: dict) -> None:
    """
    Reject BranchSpec first-turn min/max pairs where min exceeds max.

    ## WRITTEN BY AI ##
    """
    with pytest.raises(ValidationError, match="_min must be <= .*_max"):
        BranchSpec(at_turn=0, turns=1, **kwargs)


@pytest.mark.regression
def test_synthetic_text_accepts_min_equal_to_max() -> None:
    """
    Accept min == max and min < max ranges as valid configuration.

    ## WRITTEN BY AI ##
    """
    args = SyntheticTextDataArgs(
        prompt_tokens=16,
        prompt_tokens_min=16,
        prompt_tokens_max=16,
        output_tokens=8,
        output_tokens_min=4,
        output_tokens_max=12,
    )
    assert args.prompt_tokens_min == args.prompt_tokens_max == 16
