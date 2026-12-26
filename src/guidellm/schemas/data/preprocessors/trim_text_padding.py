from __future__ import annotations

from typing import Literal

from pydantic import Field

from guidellm.schemas.data.entrypoints import DataPreprocessorArgs


@DataPreprocessorArgs.register("trim_text_padding")
class TrimTextPaddingArgs(DataPreprocessorArgs):
    """Trim trailing padding turns from fixed-width text datasets."""

    kind: Literal["trim_text_padding"] = Field(
        default="trim_text_padding",
        description="Type identifier for the text padding preprocessor.",
    )
