"""Unit tests for credential masking helpers."""

from __future__ import annotations

import pytest

from guidellm.utils.secrets import (
    MASKED_VALUE,
    is_secret_name,
    mask_query_params,
    mask_request_kwargs,
    mask_secret_values,
    mask_url_credentials,
)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("name", "secret"),
    [
        ("Authorization", True),
        ("api_key", True),
        ("api-key", True),
        ("key", True),
        ("access_token", True),
        ("client_secret", True),
        ("password", True),
        ("api-version", False),
        ("model", False),
        ("deployment", False),
    ],
)
def test_is_secret_name(name: str, secret: bool):
    assert is_secret_name(name) is secret


@pytest.mark.smoke
def test_mask_secret_values_masks_only_credential_names():
    values = {"api_key": "sk-1", "token": 42, "api-version": "2024-10-21"}

    masked = mask_secret_values(values)

    assert masked == {
        "api_key": MASKED_VALUE,
        "token": MASKED_VALUE,
        "api-version": "2024-10-21",
    }
    assert values["api_key"] == "sk-1"


@pytest.mark.sanity
@pytest.mark.parametrize("values", [None, {}])
def test_mask_secret_values_passes_empty_through(values):
    assert mask_secret_values(values) is values


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8000", "http://localhost:8000"),
        ("localhost:8000", "localhost:8000"),
        ("http://[::1]:8000", "http://[::1]:8000"),
        ("http://user@host:8000", "http://user@host:8000"),
        (
            "https://user:hunter2@host:8443/base",
            f"https://user:{MASKED_VALUE}@host:8443/base",
        ),
        (
            "http://user:hunter2@[::1]:8000",
            f"http://user:{MASKED_VALUE}@[::1]:8000",
        ),
        (
            "https://host/base?api_key=sk-1&api-version=2024",
            f"https://host/base?api_key={MASKED_VALUE}&api-version=2024",
        ),
        ("https://host/base?api-version=2024", "https://host/base?api-version=2024"),
    ],
)
def test_mask_url_credentials(url: str, expected: str):
    assert mask_url_credentials(url) == expected


@pytest.mark.sanity
@pytest.mark.parametrize("value", [None, "", 8000])
def test_mask_url_credentials_ignores_non_urls(value):
    assert mask_url_credentials(value) == value


@pytest.mark.smoke
def test_mask_request_kwargs_masks_url_headers_and_params():
    kwargs = {
        "method": "GET",
        "url": "http://user:hunter2@host/health",
        "headers": {"Authorization": "Bearer sk-1", "Accept": "*/*"},
        "params": {"key": "sk-2", "verbose": "1"},
    }

    masked = mask_request_kwargs(kwargs)

    assert masked == {
        "method": "GET",
        "url": f"http://user:{MASKED_VALUE}@host/health",
        "headers": {"Authorization": MASKED_VALUE, "Accept": "*/*"},
        "params": {"key": MASKED_VALUE, "verbose": "1"},
    }
    assert kwargs["url"] == "http://user:hunter2@host/health"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-1"


@pytest.mark.sanity
@pytest.mark.parametrize("value", [None, True, False, "/health"])
def test_mask_request_kwargs_ignores_non_dicts(value):
    assert mask_request_kwargs(value) == value


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("user:dummy-password@localhost:8000", "user:**********@localhost:8000"),
        (
            "user:pw@localhost:8000/v1?api_key=k&x=1",
            "user:**********@localhost:8000/v1?api_key=**********&x=1",
        ),
        ("localhost:8000/v1", "localhost:8000/v1"),
        ("localhost:8000", "localhost:8000"),
        ("user@localhost:8000", "user@localhost:8000"),
    ],
)
def test_mask_url_credentials_scheme_less(url: str, expected: str):
    assert mask_url_credentials(url) == expected


@pytest.mark.smoke
def test_mask_query_params_forms():
    pairs = [("api_key", "k1"), ("api_key", "k2"), ("api-version", "2024")]
    assert mask_query_params(pairs) == [
        ("api_key", MASKED_VALUE),
        ("api_key", MASKED_VALUE),
        ("api-version", "2024"),
    ]
    assert pairs[0] == ("api_key", "k1")
    assert mask_query_params("api_key=k&x=1") == "api_key=**********&x=1"
    assert mask_query_params("x=1&y=2") == "x=1&y=2"
    assert mask_query_params({"token": "t", "x": 1}) == {"token": MASKED_VALUE, "x": 1}
    assert mask_query_params(None) is None
    assert mask_query_params([]) == []


@pytest.mark.smoke
def test_mask_request_kwargs_masks_auth_cookies_and_param_forms():
    class _Auth:
        pass

    probe = {
        "url": "http://localhost/health",
        "params": [("api_key", "dummy-key"), ("x", "1")],
        "headers": [("Authorization", "Bearer t")],
        "auth": ("user", "dummy-password"),
        "cookies": {"session": "dummy-cookie"},
        "timeout": 5,
    }
    masked = mask_request_kwargs(probe)
    assert masked["params"] == [("api_key", MASKED_VALUE), ("x", "1")]
    assert masked["headers"] == [("Authorization", MASKED_VALUE)]
    assert masked["auth"] == ("user", MASKED_VALUE)
    assert masked["cookies"] == {"session": MASKED_VALUE}
    assert masked["timeout"] == 5
    assert probe["auth"] == ("user", "dummy-password")
    assert probe["cookies"] == {"session": "dummy-cookie"}

    other = mask_request_kwargs(
        {"params": "api_key=dummy-key", "auth": _Auth(), "cookies": [("s", "c")]}
    )
    assert other["params"] == "api_key=**********"
    assert other["auth"] == MASKED_VALUE
    assert other["cookies"] == [("s", MASKED_VALUE)]
    assert mask_request_kwargs({"auth": None})["auth"] is None
