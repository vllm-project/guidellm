"""Tests for counting output tokens when the server reports no usage."""

from unittest.mock import Mock, patch

import pytest

from guidellm.benchmark.output_tokens import OutputTokenCounter
from guidellm.schemas.data.tokenizers import HuggingFaceTokenizerArgs

CONFIG = HuggingFaceTokenizerArgs(model="test-tokenizer")


def _tokenizer_factory(error: Exception | None = None):
    tokenizer = Mock()
    tokenizer.encode = Mock(side_effect=lambda text, **_: text.split())
    factory = Mock(side_effect=error, return_value=tokenizer)
    return factory, tokenizer


async def _load_counter(factory) -> OutputTokenCounter:
    with patch(
        "guidellm.benchmark.output_tokens.TokenizerRegistry.create",
        return_value=factory,
    ):
        return await OutputTokenCounter.load(CONFIG)


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_counts_text_with_the_benchmark_tokenizer():
    """
    The counter encodes the text without special tokens and returns the length.

    ## WRITTEN BY AI ##
    """
    factory, tokenizer = _tokenizer_factory()
    counter = await _load_counter(factory)

    assert counter("one two three") == 3
    tokenizer.encode.assert_called_once_with("one two three", add_special_tokens=False)


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_tokenizer_load_failure_returns_no_counter_and_warns():
    """
    If the tokenizer cannot be loaded there is no counter, so no response text
    is kept and counts keep the request target; the failure is logged.

    ## WRITTEN BY AI ##
    """
    factory, _ = _tokenizer_factory(error=OSError("no such tokenizer"))

    with patch("guidellm.benchmark.output_tokens.logger") as logger:
        counter = await _load_counter(factory)

    assert counter is None
    logger.warning.assert_called_once()
