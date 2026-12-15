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
        pairs = parse_qsl(query, keep_blank_values=True)
        if any(is_secret_name(name) for name, _ in pairs):
            query = urlencode(
                [
                    (name, MASKED_VALUE if is_secret_name(name) else value)
                    for name, value in pairs
                ],
                safe="*",
            )

    if netloc == parts.netloc and query == parts.query:
        return url

    return urlunsplit(parts._replace(netloc=netloc, query=query))


def mask_request_kwargs(kwargs: Any) -> Any:
    """
    Mask credentials in request keyword arguments, such as a health probe.

    Masks the ``url`` with :func:`mask_url_credentials` and the ``headers`` and
    ``params`` mappings with :func:`mask_secret_values`. Other keys are kept.

    :param kwargs: Request keyword arguments, or any non-dict value
    :return: A masked copy of the dict, or the value unchanged if not a dict
    """
    if not isinstance(kwargs, dict):
        return kwargs

    masked = dict(kwargs)
    if "url" in masked:
        masked["url"] = mask_url_credentials(masked["url"])
    for field in ("headers", "params"):
        if isinstance(masked.get(field), Mapping):
            masked[field] = mask_secret_values(masked[field])

    return masked
