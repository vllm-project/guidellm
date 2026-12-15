"""
Helpers for keeping credentials out of serialized reports and console output.

Names are matched case-insensitively by substring, so request headers, query
parameters and URL userinfo that carry a token are written as a fixed mask while
the in-memory values used to send requests stay intact.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

__all__ = [
    "MASKED_VALUE",
    "SECRET_NAME_PARTS",
    "is_secret_name",
    "mask_query_params",
    "mask_request_kwargs",
    "mask_secret_values",
    "mask_url_credentials",
]

SECRET_NAME_PARTS = (
    "auth",
    "cookie",
    "credential",
    "key",
    "password",
    "secret",
    "token",
)
MASKED_VALUE = "**********"
_SCHEMELESS_PREFIX = "http://"

ValueT = TypeVar("ValueT")


def is_secret_name(name: str) -> bool:
    """
    :param name: Header, query parameter or field name
    :return: True when the name looks like it carries a credential
    """
    lowered = name.lower()
    return any(part in lowered for part in SECRET_NAME_PARTS)


def mask_secret_values(
    values: Mapping[str, ValueT] | None,
) -> dict[str, ValueT | str] | None:
    """
    Replace the values of credential-like names with ``MASKED_VALUE``.

    :param values: Mapping of names to values, such as headers or query params
    :return: A copy with credential values masked, or the input when empty
    """
    if not values:
        return values  # type: ignore[return-value]

    return {
        name: (MASKED_VALUE if is_secret_name(str(name)) else value)
        for name, value in values.items()
    }


def mask_url_credentials(url: Any) -> Any:
    """
    Mask the password in a URL's userinfo and credential-like query values.

    Non-string values and URLs without credentials are returned unchanged, so
    the output is byte-for-byte identical to the input in the common case.

    :param url: URL to mask, for example a backend ``target``
    :return: The URL with its password and credential query values masked
    """
    if not isinstance(url, str) or not url:
        return url

    if "://" not in url:
        # Scheme-less targets such as ``user:pass@host:8000`` are accepted by
        # the backends, which add ``http://`` before parsing; do the same and
        # strip it again so the original spelling is kept.
        masked = mask_url_credentials(f"{_SCHEMELESS_PREFIX}{url}")
        return (
            url
            if masked == f"{_SCHEMELESS_PREFIX}{url}"
            else masked.removeprefix(_SCHEMELESS_PREFIX)
        )

    try:
        parts = urlsplit(url)
        password = parts.password
    except ValueError:
        return url

    netloc = parts.netloc
    if password:
        userinfo, _, hostinfo = netloc.rpartition("@")
        username, _, _ = userinfo.partition(":")
        netloc = f"{username}:{MASKED_VALUE}@{hostinfo}"

    query = parts.query
    if query:
        query = _mask_query_string(query)

    if netloc == parts.netloc and query == parts.query:
        return url

    return urlunsplit(parts._replace(netloc=netloc, query=query))


def _mask_query_string(query: str) -> str:
    """Mask credential-like values in a query string; unchanged if none match."""
    pairs = parse_qsl(query, keep_blank_values=True)
    if not any(is_secret_name(name) for name, _ in pairs):
        return query
    return urlencode(
        [
            (name, MASKED_VALUE if is_secret_name(name) else value)
            for name, value in pairs
        ],
        safe="*",
    )


def _is_pair_sequence(value: Any) -> bool:
    return isinstance(value, list | tuple) and all(
        isinstance(item, list | tuple) and len(item) == 2  # noqa: PLR2004
        for item in value
    )


def mask_query_params(params: Any) -> Any:
    """
    Mask credential-like values in request headers or query parameters.

    Accepts the forms HTTP clients take: a mapping, a sequence of
    ``(name, value)`` pairs (duplicates and order are kept) or a query string.
    Other values are returned unchanged.

    :param params: Headers or query parameters
    :return: A masked copy, or the input when nothing needs masking
    """
    if isinstance(params, Mapping):
        return mask_secret_values(params)
    if isinstance(params, str):
        return _mask_query_string(params)
    if params and _is_pair_sequence(params):
        return [
            (name, MASKED_VALUE if is_secret_name(str(name)) else value)
            for name, value in params
        ]
    return params


def _mask_auth(auth: Any) -> Any:
    """Keep a basic-auth username, mask the password or any other auth object."""
    if auth is None:
        return None
    if isinstance(auth, list | tuple) and len(auth) == 2:  # noqa: PLR2004
        return (auth[0], MASKED_VALUE)
    return MASKED_VALUE


def _mask_cookies(cookies: Any) -> Any:
    """Mask every cookie value; cookie names are kept when they are listed."""
    if cookies is None:
        return None
    if isinstance(cookies, Mapping):
        return dict.fromkeys(cookies, MASKED_VALUE)
    if _is_pair_sequence(cookies):
        return [(name, MASKED_VALUE) for name, _ in cookies]
    return MASKED_VALUE


def mask_request_kwargs(kwargs: Any) -> Any:
    """
    Mask credentials in request keyword arguments, such as a health probe.

    Masks the ``url`` with :func:`mask_url_credentials`, the ``headers`` and
    ``params`` with :func:`mask_query_params`, the ``auth`` password (or the
    whole auth object) and every ``cookies`` value. Other keys are kept.

    :param kwargs: Request keyword arguments, or any non-dict value
    :return: A masked copy of the dict, or the value unchanged if not a dict
    """
    if not isinstance(kwargs, dict):
        return kwargs

    masked = dict(kwargs)
    if "url" in masked:
        masked["url"] = mask_url_credentials(masked["url"])
    for field in ("headers", "params"):
        if field in masked:
            masked[field] = mask_query_params(masked[field])
    if "auth" in masked:
        masked["auth"] = _mask_auth(masked["auth"])
    if "cookies" in masked:
        masked["cookies"] = _mask_cookies(masked["cookies"])

    return masked
