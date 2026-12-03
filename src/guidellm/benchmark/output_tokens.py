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

    def __init__(self, config: DataTokenizerArgs, tokenizer: DataTokenizer):
        """
        :param config: The resolved tokenizer configuration for the benchmark
        :param tokenizer: The loaded tokenizer
        """
        self._config = config
        self._tokenizer = tokenizer
        self._warned = False

    @classmethod
    async def load(cls, config: DataTokenizerArgs) -> OutputTokenCounter | None:
        """
        Load the tokenizer before the benchmark starts.

        :param config: The resolved tokenizer configuration for the benchmark
        :return: A counter, or None with a warning if the tokenizer failed to load,
            in which case responses without usage keep the requested output length
        """
        try:
            tokenizer = TokenizerRegistry.create(config)
            await asyncio.to_thread(tokenizer)
        except Exception as err:  # noqa: BLE001
            logger.warning(
                "Tokenizer '{}' could not be loaded ({}); if the server returns no "
                "token usage, output token counts fall back to the requested "
                "output length.",
                config.model,
                err,
            )
            return None

        return cls(config, tokenizer)

    def __call__(self, text: str) -> int:
        """
        Count the tokens of a response's output text.

        :param text: Reasoning text followed by the response text
        :return: The token count
        """
        if not self._warned:
            self._warned = True
            logger.warning(
                "The server returned no token usage; counting output tokens from "
                "the response text with tokenizer '{}'.",
                self._config.model,
            )
        return len(self._tokenizer().encode(text, add_special_tokens=False))
