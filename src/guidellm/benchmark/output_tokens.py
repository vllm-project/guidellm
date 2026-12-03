"""Count output tokens from response text when the server reports no usage.

Without a count, a response's output token metrics fall back to the request's
target output length, which overstates throughput when generation stops early.
The counts are filled in after a benchmark's requests finish, in the main
process, so neither the workers nor the result drain ever wait on a tokenizer.
"""

from __future__ import annotations

import asyncio

from guidellm.data.tokenizers import DataTokenizer, TokenizerRegistry
from guidellm.logger import logger
from guidellm.schemas.data import DataTokenizerArgs

__all__ = ["OutputTokenCounter"]


class OutputTokenCounter:
    """Count the tokens of response text with the benchmark's tokenizer."""

    def __init__(
        self,
        config: DataTokenizerArgs,
        tokenizer: DataTokenizer | None,
        load_error: Exception | None = None,
    ):
        """
        :param config: The resolved tokenizer configuration for the benchmark
        :param tokenizer: The loaded tokenizer, or None to leave counts unset
        :param load_error: Why the tokenizer could not be loaded, if it failed
        """
        self._config = config
        self._tokenizer = tokenizer
        self._load_error = load_error
        self._warned = False

    @classmethod
    async def load(cls, config: DataTokenizerArgs) -> OutputTokenCounter:
        """
        Load the tokenizer before the benchmark starts.

        :param config: The resolved tokenizer configuration for the benchmark
        :return: A counter, which returns None and warns once if the tokenizer
            failed to load
        """
        try:
            tokenizer = TokenizerRegistry.create(config)
            await asyncio.to_thread(tokenizer)
        except Exception as err:  # noqa: BLE001
            return cls(config, None, err)

        return cls(config, tokenizer)

    def __call__(self, text: str) -> int | None:
        """
        Count the tokens of a response's output text.

        :param text: Reasoning text followed by the response text
        :return: The token count, or None if no tokenizer could be loaded
        """
        if self._tokenizer is None:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "The server returned no token usage and tokenizer '{}' could "
                    "not be loaded ({}); output token counts fall back to the "
                    "requested output length.",
                    self._config.model,
                    self._load_error,
                )
            return None

        if not self._warned:
            self._warned = True
            logger.warning(
                "The server returned no token usage; counting output tokens from "
                "the response text with tokenizer '{}'.",
                self._config.model,
            )
        return len(self._tokenizer().encode(text, add_special_tokens=False))
