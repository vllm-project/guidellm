from __future__ import annotations

import json as std_json
from abc import ABC, abstractmethod

from pydantic_core import from_json, to_json

__all__ = ["json"]


class JSONLike(ABC):
    """
    An ABC that defines an interface similar to the `json` module,
    allowing for interchangeable use of different JSON libraries.
    """

    def load(self, fp, /, *args, **kwargs) -> object:
        """load from file-like object"""
        return self.loads(fp.read(), *args, **kwargs)

    @abstractmethod
    def loads(self, s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""

    def dump(self, obj: object, fp, /, *args, **kwargs) -> None:
        """dump to file-like object"""
        fp.write(self.dumps(obj, *args, **kwargs))

    def dumps(self, obj: object, /, *args, **kwargs) -> str:
        """dump to string"""
        return self.dumpb(obj, *args, **kwargs).decode("utf-8")

    @abstractmethod
    def dumpb(self, obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""

    class JSONDecodeError(std_json.JSONDecodeError):
        """Exception raised for errors in the decoding process."""


class Jiter(JSONLike):
    """
    A class that emulates the `json` module but uses the Jiter library contained in
    `pydantic_core` for serialization and deserialization.
    """

    def loads(self, s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""
        try:
            return from_json(s, *args, **kwargs)
        except ValueError as e:
            raise self.JSONDecodeError(str(e), str(s), 0) from e

    def dumpb(self, obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""
        return to_json(obj, *args, **kwargs)


class ORJSON(JSONLike):
    """
    A class that emulates the `json` module but uses the ORJSON library.
    """

    def loads(self, s: str | bytes | bytearray, /, *args, **kwargs) -> object:
        """load from string or bytes"""
        try:
            return orjson.loads(s, *args, **kwargs)
        except orjson.JSONDecodeError as e:
            raise self.JSONDecodeError(e.msg, e.doc, e.pos) from e

    def dumpb(self, obj: object, /, *args, **kwargs) -> bytes:
        """dump to bytes"""
        return orjson.dumps(obj, *args, **kwargs)


# Attempt to import ORJSON; if unavailable, fall back to Jiter
json: JSONLike
try:
    import orjson

    json = ORJSON()
except ImportError:
    json = Jiter()
