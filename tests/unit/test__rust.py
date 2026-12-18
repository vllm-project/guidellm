"""Tests for the connector's native Rust extension module."""

from importlib.metadata import version

import pytest
from packaging.version import Version

from guidellm._rust import hello_world, version_info


class TestNativeRustExtension:
    """Tests for the native Rust extension module.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.smoke
    def test_hello_world_returns_string(self):
        """Verify the connector exposes the Rust core's greeting as a Python string.

        ## WRITTEN BY AI ##
        """
        result = hello_world()
        assert isinstance(result, str)
        assert result == "Hello from GuideLLM Rust!"

    @pytest.mark.smoke
    def test_version_info_returns_dict(self):
        """Verify the native and installed Python versions agree.

        ## WRITTEN BY AI ##
        """
        info = version_info()
        assert Version(info["version"]) == Version(version("guidellm"))
        assert info["git_sha"] == "unknown"
        assert info["git_branch"] == "unknown"
        assert info["git_describe"] == "unknown"
