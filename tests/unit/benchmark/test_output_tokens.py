"""Tests for counting output tokens when the server reports no usage."""

from unittest.mock import Mock, patch

import pytest

from guidellm.benchmark.output_tokens import OutputTokenCounter
from guidellm.schemas.data.tokenizers import HuggingFaceTokenizerArgs

CONFIG = HuggingFaceTokenizerArgs(model="test-tokenizer")


def _tokenizer_factory(error: Exception | None = None):
    tokenizer = Mock(
        side_effect=lambda texts, **_: {"input_ids": [text.split() for text in texts]}
    )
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
    The counter encodes the texts in one batch without special tokens and returns
    each length.

    ## WRITTEN BY AI ##
    """
    factory, tokenizer = _tokenizer_factory()
    counter = await _load_counter(factory)

    assert counter(["one two three", "four"]) == [3, 1]
    tokenizer.assert_called_once_with(
        ["one two three", "four"], add_special_tokens=False, return_attention_mask=False
    )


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


@pytest.mark.sanity
@pytest.mark.asyncio
async def test_counts_more_texts_than_one_batch(monkeypatch):
    """
    Texts beyond one batch are encoded in further calls, and every text keeps
    its own count in order.

    ## WRITTEN BY AI ##
    """
    monkeypatch.setattr(OutputTokenCounter, "batch_size", 2)
    factory, tokenizer = _tokenizer_factory()
    counter = await _load_counter(factory)

    assert counter(["a", "b c", "d e f", "g h i j", "k"]) == [1, 2, 3, 4, 1]
    assert tokenizer.call_count == 3
