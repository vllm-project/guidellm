from __future__ import annotations

from typing import Any

from guidellm.data.preprocessors.preprocessor import (
    DatasetPreprocessor,
    PreprocessorRegistry,
)
from guidellm.schemas.data.preprocessors import TrimTextPaddingArgs

__all__ = ["TrimTextPadding"]


def _is_text_padding(item: dict[str, Any]) -> bool:
    """Only empty text paired with a zero output count can be padding."""
    if item.keys() != {"text_column", "output_tokens_count_column"}:
        return False
    texts = item["text_column"]
    counts = item["output_tokens_count_column"]
    if not isinstance(texts, list) or not isinstance(counts, list):
        return False
    if len(texts) != 1 or len(counts) != 1:
        return False
    return (texts[0] is None or texts[0] == "") and (
        counts[0] is None or (type(counts[0]) is int and counts[0] == 0)
    )


@PreprocessorRegistry.register("trim_text_padding")
class TrimTextPadding(DatasetPreprocessor):
    """Remove trailing padding turns from mapped, fixed-width text datasets."""

    def __init__(self, config: TrimTextPaddingArgs) -> None:
        self.config = config

    def __call__(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        Trim a contiguous padding suffix without changing explicit graphs.

        :param items: Mapped columns for each turn in one dataset row.
        :return: The populated turns in their original order.
        :raises ValueError: If padding precedes a real turn or fills the row.
        """
        if any(item.get("conversation_turns_column") for item in items):
            return items

        first_padding = None
        for index, item in enumerate(items):
            if _is_text_padding(item):
                if first_padding is None:
                    first_padding = index
            elif first_padding is not None:
                raise ValueError(
                    "Text padding before a non-padding turn; refusing to reindex"
                )

        if first_padding is None:
            return items
        if first_padding == 0:
            raise ValueError("All-padding conversation; check the source dataset")
        return items[:first_padding]
