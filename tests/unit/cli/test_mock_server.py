"""Mock server CLI options."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from click.testing import CliRunner

from guidellm.cli.mock_server import mock_server
from guidellm.schemas.mock_server import MockServerConfig


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], {}),
        (
            [
                "--enable-per-request-metrics",
                "--per-request-spec-decode-metrics",
                "detailed",
                "--num-speculative-tokens",
                "2",
                "--spec-acceptance",
                "3,0,1",
            ],
            {
                "enable_per_request_metrics": True,
                "per_request_spec_decode_metrics": "detailed",
                "num_speculative_tokens": 2,
                "spec_acceptance": [3, 0, 1],
            },
        ),
    ],
)
def test_mock_server_options(args, expected):
    """
    Pass metric settings to the server.

    ## WRITTEN BY AI ##
    """
    with patch("guidellm.entrypoints.MockServer") as server:
        result = CliRunner().invoke(mock_server, args)
    assert result.exit_code == 0, result.output
    config = server.call_args.args[0]
    assert config == MockServerConfig(**expected)
    server.return_value.run.assert_called_once_with()


@pytest.mark.sanity
@pytest.mark.parametrize("value", ["", ",1", "1,,2", "1,", "1,a", "1.2", "1,-2"])
def test_invalid_spec_acceptance(value):
    """
    Reject malformed patterns as usage errors.

    ## WRITTEN BY AI ##
    """
    with patch("guidellm.entrypoints.MockServer") as server:
        result = CliRunner().invoke(mock_server, ["--spec-acceptance", value])
    assert result.exit_code == 2
    assert "Invalid value for '--spec-acceptance'" in result.output
    server.assert_not_called()
