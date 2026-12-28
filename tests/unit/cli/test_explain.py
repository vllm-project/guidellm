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
@pytest.mark.parametrize(
    "args", [["missing"], ["profile", "missing"], ["profile", "CONCURRENT"]]
)
def test_explain_unknown_input(args):
    """Reject unknown options and kinds clearly.

    ## WRITTEN BY AI ##
    """
    result = CliRunner().invoke(cli, ["explain", *args])
    assert result.exit_code == 2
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
    assert invalid.exit_code == 2
    assert "does not support registered kinds" in invalid.output


@pytest.mark.regression
@pytest.mark.parametrize(("short", "long"), [("-l", "--label"), ("-c", "--config")])
def test_explain_short_alias(short, long):
    """Explain short aliases using the same metadata as long options.

    ## WRITTEN BY AI ##
    """
    runner = CliRunner()
    short_result = runner.invoke(cli, ["explain", "--", short])
    long_result = runner.invoke(cli, ["explain", "--", long])
    assert short_result.exit_code == 0, short_result.output
    assert long_result.exit_code == 0, long_result.output
    assert short_result.output == long_result.output
