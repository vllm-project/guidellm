"""
Unit tests for OpenAI request handlers.

### WRITTEN BY AI ###
"""

from __future__ import annotations

import pytest

from guidellm.schemas import GenerationRequest


@pytest.fixture
def generation_request():
    """Create a basic GenerationRequest for testing."""
    return GenerationRequest(
        columns={"text_column": ["test prompt"]},
    )
