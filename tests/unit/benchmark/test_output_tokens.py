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
async def test_tokenizer_load_failure_returns_none_and_warns_once():
    """
    If the tokenizer cannot be loaded, counting returns None so the request
    target stays in place, and the warning is logged only once.

    ## WRITTEN BY AI ##
    """
    factory, _ = _tokenizer_factory(error=OSError("no such tokenizer"))
    counter = await _load_counter(factory)

    with patch("guidellm.benchmark.output_tokens.logger") as logger:
        assert counter("one two") is None
        assert counter("three") is None

    logger.warning.assert_called_once()
