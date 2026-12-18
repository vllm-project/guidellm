"""Structural protocols shared by the data pipeline and the scheduler."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

__all__ = ["InfiniteDataset"]


@runtime_checkable
class InfiniteDataset(Protocol):
    """
    An iterable that can report whether its iteration ends.

    Implemented by deserializers and data loaders so that callers can refuse to
    buffer an unbounded stream, for example when prefetching every request.
    """

    def is_infinite(self) -> bool:
        """
        :return: ``True`` when iteration does not stop on its own
        """
