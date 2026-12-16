from __future__ import annotations

from typing import Protocol

from pydantic_core import from_json, to_json

__all__ = ["json"]


class JSONLike(Protocol):
    """
    A protocol that defines an interface similar to the `json` module,
    allowing for interchangeable use of different JSON libraries.
    """

    @staticmethod
    def load(fp, /, *args, **kwargs) -> object:
        """load from file-like object"""

    @staticmethod
    def loads(s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""

    @staticmethod
    def dump(obj: object, fp, /, *args, **kwargs) -> None:
        """dump to file-like object"""

    @staticmethod
    def dumps(obj: object, /, *args, **kwargs) -> str:
        """dump to string"""

    @staticmethod
    def dumpb(obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""


class Jiter(JSONLike):
    """
    A class that emulates the `json` module but uses the Jiter library contained in
    `pydantic_core` for serialization and deserialization.
    """

    @staticmethod
    def load(fp, /, *args, **kwargs) -> object:
        """load from file-like object"""
        return from_json(fp.read(), *args, **kwargs)

    @staticmethod
    def loads(s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""
        return from_json(s, *args, **kwargs)

    @staticmethod
    def dump(obj: object, fp, /, *args, **kwargs) -> None:
        """dump to file-like object"""
        fp.write(to_json(obj, *args, **kwargs))

    @staticmethod
    def dumps(obj: object, /, *args, **kwargs) -> str:
        """dump to string"""
        return to_json(obj, *args, **kwargs).decode("utf-8")

    @staticmethod
    def dumpb(obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""
        return to_json(obj, *args, **kwargs)


class ORJSON(JSONLike):
    """
    A class that emulates the `json` module but uses the ORJSON library.
    """

    @staticmethod
    def load(fp, /, *args, **kwargs) -> object:
        """load from file-like object"""
        return orjson.loads(fp.read(), *args, **kwargs)

    @staticmethod
    def loads(s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""
        return orjson.loads(s, *args, **kwargs)

    @staticmethod
    def dump(obj: object, fp, /, *args, **kwargs) -> None:
        """dump to file-like object"""
        fp.write(orjson.dumps(obj, *args, **kwargs))

    @staticmethod
    def dumps(obj: object, /, *args, **kwargs) -> str:
        """dump to string"""
        return orjson.dumps(obj, *args, **kwargs).decode("utf-8")

    @staticmethod
    def dumpb(obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""
        return orjson.dumps(obj, *args, **kwargs)


# Attempt to import ORJSON; if unavailable, fall back to Jiter
try:
    import orjson

    json: JSONLike = ORJSON()
except ImportError:
    json: JSONLike = Jiter()
