"""Identity and structural checks for the shared InfiniteDataset protocol."""

from __future__ import annotations

import pytest

from guidellm.data.loaders.torch import InfiniteDataset as LoaderInfiniteDataset
from guidellm.scheduler.scheduler import InfiniteDataset as SchedulerInfiniteDataset
from guidellm.schemas.data import InfiniteDataset


@pytest.mark.smoke
def test_infinite_dataset_is_one_object_across_all_paths():
    """
    The protocol reachable from schemas, the scheduler, and the torch loader
    is a single class object.

    ## WRITTEN BY AI ##
    """
    assert SchedulerInfiniteDataset is InfiniteDataset
    assert LoaderInfiniteDataset is InfiniteDataset


@pytest.mark.smoke
def test_runtime_checkable_accepts_minimal_implementation():
    """
    A class defining only ``is_infinite`` satisfies ``isinstance`` checks
    against the protocol in both consumers.

    ## WRITTEN BY AI ##
    """

    class _Finite:
        def is_infinite(self) -> bool:
            return False

    instance = _Finite()
    assert isinstance(instance, InfiniteDataset)
    assert isinstance(instance, SchedulerInfiniteDataset)
    assert isinstance(instance, LoaderInfiniteDataset)


@pytest.mark.smoke
def test_runtime_checkable_rejects_missing_method():
    """
    A class without ``is_infinite`` does not satisfy the protocol.

    ## WRITTEN BY AI ##
    """

    class _Plain:
        pass

    assert not isinstance(_Plain(), InfiniteDataset)
