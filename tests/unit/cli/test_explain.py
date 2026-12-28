"""Tests for the configuration explanation command."""

import pytest
from click.testing import CliRunner

from guidellm.__main__ import cli


@pytest.mark.regression
def test_explain_profile_kind():
    """Describe a profile using its actual schema.

    ## WRITTEN BY AI ##
    """
    result = CliRunner().invoke(cli, ["explain", "profile", "concurrent"])
    assert result.exit_code == 0, result.output
    assert "streams (required)" in result.output
    assert "Concurrent stream counts" in result.output


@pytest.mark.regression
def test_explain_profile_lists_kinds():
    """Show available kinds when no kind is specified.

    ## WRITTEN BY AI ##
    """
    result = CliRunner().invoke(cli, ["explain", "--", "--profile"])
    assert result.exit_code == 0, result.output
    assert "concurrent" in result.output


@pytest.mark.regression
@pytest.mark.parametrize("args", [["missing"], ["profile", "missing"]])
def test_explain_unknown_input(args):
    """Reject unknown options and kinds clearly.

    ## WRITTEN BY AI ##
    """
    result = CliRunner().invoke(cli, ["explain", *args])
    assert result.exit_code != 0
    assert "Unknown" in result.output


@pytest.mark.regression
def test_explain_non_registry_option():
    """Explain an ordinary option without treating it as a registry.

    ## WRITTEN BY AI ##
    """
    runner = CliRunner()
    result = runner.invoke(cli, ["explain", "disable-console"])
    assert result.exit_code == 0, result.output
    assert "Disable all outputs" in result.output
    invalid = runner.invoke(cli, ["explain", "disable-console", "anything"])
    assert invalid.exit_code != 0
    assert "does not support registered kinds" in invalid.output
