from __future__ import annotations

import asyncio
import contextlib
import multiprocessing
import queue
import threading
from typing import Any, TypeVar

import culsans
import pytest
from pydantic import BaseModel

from guidellm.utils.messaging import (
    InterProcessMessaging,
    InterProcessMessagingManagerQueue,
    InterProcessMessagingPipe,
    InterProcessMessagingQueue,
    ReceiveMessageT,
    SendMessageT,
)
from tests.unit.testing_utils import async_timeout, wait_until

# Stop threads poll an empty queue several times before exiting; a short sleep
# is not a reliable bound under CI load.
_LIFECYCLE_STOP_TIMEOUT = 2.0


async def _await_lifecycle_stop(instance: InterProcessMessaging) -> None:
    """Wait until send/receive threads have stopped after stop criteria fire."""
    send_event = instance.send_stopped_event
    receive_event = instance.receive_stopped_event
    send_task = instance.send_task
    receive_task = instance.receive_task
    assert send_event is not None
    assert receive_event is not None
    assert send_task is not None
    assert receive_task is not None

    send_stopped, receive_stopped = await asyncio.gather(
        asyncio.to_thread(send_event.wait, _LIFECYCLE_STOP_TIMEOUT),
        asyncio.to_thread(receive_event.wait, _LIFECYCLE_STOP_TIMEOUT),
    )
    assert send_stopped
    assert receive_stopped
    await asyncio.wait_for(
        asyncio.gather(send_task, receive_task), timeout=_LIFECYCLE_STOP_TIMEOUT
    )


class MockMessage(BaseModel):
    content: str
    num: int


@pytest.fixture(
    params=[
        {"ctx_name": "forkserver"},
        {"ctx_name": "spawn"},
    ],
    ids=["forkserver_ctx", "spawn_ctx"],
)
def multiprocessing_contexts(request):
    context = multiprocessing.get_context(request.param["ctx_name"])
    manager = context.Manager()
    try:
        yield manager, context
    finally:
        manager.shutdown()


def test_send_message_type():
    """Test that SendMessageT is filled out correctly as a TypeVar."""
    assert isinstance(SendMessageT, type(TypeVar("test")))
    assert SendMessageT.__name__ == "SendMessageT"
    assert SendMessageT.__bound__ is Any
    assert SendMessageT.__constraints__ == ()


def test_receive_message_type():
    """Test that ReceiveMessageT is filled out correctly as a TypeVar."""
    assert isinstance(ReceiveMessageT, type(TypeVar("test")))
    assert ReceiveMessageT.__name__ == "ReceiveMessageT"
    assert ReceiveMessageT.__bound__ is Any
    assert ReceiveMessageT.__constraints__ == ()


class TestInterProcessMessaging:
    """Test suite for InterProcessMessaging abstract base class."""

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test InterProcessMessaging abstract class signatures."""
        assert hasattr(InterProcessMessaging, "__init__")
        assert hasattr(InterProcessMessaging, "create_worker_copy")
        assert hasattr(InterProcessMessaging, "create_send_messages_threads")
        assert hasattr(InterProcessMessaging, "create_receive_messages_threads")
        assert hasattr(InterProcessMessaging, "start")
        assert hasattr(InterProcessMessaging, "stop")
        assert hasattr(InterProcessMessaging, "get")
        assert hasattr(InterProcessMessaging, "put")

        # Check abstract methods
        assert getattr(
            InterProcessMessaging.create_worker_copy, "__isabstractmethod__", False
        )
        assert getattr(
            InterProcessMessaging.create_send_messages_threads,
            "__isabstractmethod__",
            False,
        )
        assert getattr(
            InterProcessMessaging.create_receive_messages_threads,
            "__isabstractmethod__",
            False,
        )

    @pytest.mark.smoke
    def test_cannot_instantiate_directly(self):
        """Test InterProcessMessaging cannot be instantiated directly."""
        with pytest.raises(TypeError):
            InterProcessMessaging()


class TestInterProcessMessagingQueue:
    """Test suite for InterProcessMessagingQueue."""

    @pytest.fixture(
        params=[
            {
                "serialization": "dict",
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
            {
                "serialization": "sequence",
                "encoding": None,
                "max_pending_size": 10,
                "max_buffer_send_size": 2,
                "max_done_size": 5,
                "max_buffer_receive_size": 3,
                "worker_index": None,
            },
            {
                "serialization": None,
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
        ],
    )
    def valid_instances(self, multiprocessing_contexts, request):
        """Fixture providing test data for InterProcessMessagingQueue."""
        constructor_args = request.param
        manager, context = multiprocessing_contexts
        instance = InterProcessMessagingQueue(
            **constructor_args, poll_interval=0.01, mp_context=context
        )

        return instance, constructor_args, manager, context

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test InterProcessMessagingQueue inheritance and signatures."""
        assert issubclass(InterProcessMessagingQueue, InterProcessMessaging)
        assert hasattr(InterProcessMessagingQueue, "__init__")
        assert hasattr(InterProcessMessagingQueue, "create_worker_copy")
        assert hasattr(InterProcessMessagingQueue, "create_send_messages_threads")
        assert hasattr(InterProcessMessagingQueue, "create_receive_messages_threads")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test InterProcessMessagingQueue initialization."""
        instance, constructor_args, _, _ = valid_instances

        assert isinstance(instance, InterProcessMessagingQueue)
        assert instance.worker_index == constructor_args["worker_index"]
        assert instance.max_pending_size == constructor_args["max_pending_size"]
        assert instance.max_done_size == constructor_args["max_done_size"]
        assert hasattr(instance, "pending_queue")
        assert hasattr(instance, "done_queue")
        assert instance.running is False

    @pytest.mark.smoke
    def test_create_worker_copy(self, valid_instances):
        """Test InterProcessMessagingQueue.create_worker_copy."""
        instance, _, _, _ = valid_instances
        worker_index = 42

        worker_copy = instance.create_worker_copy(worker_index)

        assert isinstance(worker_copy, InterProcessMessagingQueue)
        assert worker_copy.worker_index == worker_index
        assert worker_copy.pending_queue is instance.pending_queue
        assert worker_copy.done_queue is instance.done_queue
        assert worker_copy.max_pending_size == instance.max_pending_size
        assert worker_copy.max_done_size == instance.max_done_size

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop_events_lambda",
        [
            list,
            lambda: [threading.Event()],
            lambda: [multiprocessing.Event()],
            lambda: [threading.Event(), multiprocessing.Event()],
        ],
    )
    @async_timeout(5.0)
    async def test_start_stop_lifecycle(self, valid_instances, stop_events_lambda):
        """Test InterProcessMessagingQueue start/stop lifecycle."""
        instance, _, _, _ = valid_instances
        stop_events = stop_events_lambda()

        # Initially not running
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None

        # Start should work
        await instance.start(
            send_stop_criteria=stop_events, receive_stop_criteria=stop_events
        )
        assert instance.running is True
        assert instance.send_stopped_event is not None
        assert isinstance(instance.send_stopped_event, threading.Event)
        assert instance.receive_stopped_event is not None
        assert isinstance(instance.receive_stopped_event, threading.Event)
        assert instance.shutdown_event is not None
        assert isinstance(instance.shutdown_event, threading.Event)
        assert instance.buffer_send_queue is not None
        assert isinstance(instance.buffer_send_queue, culsans.Queue)
        assert instance.buffer_receive_queue is not None
        assert isinstance(instance.buffer_receive_queue, culsans.Queue)
        assert instance.send_task is not None
        assert isinstance(instance.send_task, asyncio.Task)
        assert instance.receive_task is not None
        assert isinstance(instance.receive_task, asyncio.Task)

        # Stop should work
        if stop_events:
            for event in stop_events:
                event.set()

            await _await_lifecycle_stop(instance)

        await instance.stop()
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0)
    async def test_worker_receive_pulls_only_on_demand(self, valid_instances):
        """
        A worker must not take messages off the shared pending queue unless one
        of its consumers is waiting for a message. Otherwise messages sit in a
        busy worker's receive buffer while other workers with free capacity idle
        (https://github.com/vllm-project/guidellm/issues/1041).

        ## WRITTEN BY AI ##
        """
        instance, constructor_args, manager, context = valid_instances
        worker = instance.create_worker_copy(0, max_buffer_receive_size=1)
        num_messages = 5

        await instance.start(pydantic_models=[MockMessage])
        await worker.start(pydantic_models=[MockMessage])

        try:
            for num in range(num_messages):
                await instance.put(MockMessage(content="test", num=num), timeout=2.0)
            await asyncio.sleep(0.2)

            # No consumer is waiting: nothing should have been buffered locally
            assert worker.buffer_receive_queue is not None
            assert worker.buffer_receive_queue.qsize() == 0

            # One consumer receives exactly one message, nothing is prefetched
            received = await worker.get(timeout=2.0)
            assert received.num == 0
            await asyncio.sleep(0.2)
            assert worker.buffer_receive_queue.qsize() == 0

            # All remaining messages are still on the shared pending queue
            remaining = 0
            while True:
                try:
                    instance.pending_queue.get(timeout=0.2)
                    remaining += 1
                except queue.Empty:
                    break
            assert remaining == num_messages - 1
        finally:
            await worker.stop()
            await instance.stop()

    @pytest.fixture
    def threadless_worker(self):
        """
        A worker with a receive buffer but no receive thread, so a test decides
        when a message is buffered. No OS pipes or processes are created.

        ## WRITTEN BY AI ##
        """
        worker = InterProcessMessagingQueue(
            worker_index=0, pending_queue=queue.Queue(), done_queue=queue.Queue()
        )
        worker.buffer_receive_queue = culsans.Queue(maxsize=1)
        worker.receive_demand_event = threading.Event()
        return worker

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0, hard_fail=True)
    async def test_get_drops_demand_with_the_message(self, threadless_worker):
        """
        Demand must end in the event loop turn in which get() takes the message.
        While it lasts longer, the receive thread can pull one more message that
        no consumer waits for (https://github.com/vllm-project/guidellm/issues/1707).

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker
        worker.buffer_receive_queue.put_nowait("message")

        getter = asyncio.create_task(worker.get(timeout=2.0))
        await wait_until(worker.buffer_receive_queue.empty)

        assert worker._receive_demand == 0
        assert await getter == "message"
        assert worker._receive_demand == 0

    @pytest.mark.regression
    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [0.0, -1.0])
    @async_timeout(10.0, hard_fail=True)
    async def test_get_without_wait_empty_buffer(self, threadless_worker, timeout):
        """
        With a timeout of 0 or less and nothing buffered, get() must raise
        without asking the receive thread for a message it cannot wait for.

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker

        with pytest.raises(TimeoutError):
            await worker.get(timeout=timeout)

        assert worker._receive_demand == 0
        assert not worker.receive_demand_event.is_set()

    @pytest.mark.regression
    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [0.0, -1.0])
    @async_timeout(10.0, hard_fail=True)
    async def test_get_without_wait_buffered_message(self, threadless_worker, timeout):
        """
        With a timeout of 0 or less, get() must return a buffered message.

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker
        worker.buffer_receive_queue.put_nowait("message")

        assert await worker.get(timeout=timeout) == "message"
        assert worker._receive_demand == 0

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0, hard_fail=True)
    async def test_get_without_wait_leaves_message_for_waiting_get(
        self, threadless_worker
    ):
        """
        With a timeout of 0, get() must not take a message that was buffered for
        a get() that is still waiting.

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker
        waiting = asyncio.create_task(worker.get())
        await wait_until(lambda: worker.buffer_receive_queue.getting == 1)

        worker.buffer_receive_queue.put_nowait("message")
        with pytest.raises(TimeoutError):
            await worker.get(timeout=0)

        assert await waiting == "message"
        assert worker._receive_demand == 0

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0, hard_fail=True)
    async def test_get_without_wait_lets_other_tasks_run(self, threadless_worker):
        """
        A loop that polls an empty buffer with a timeout of 0 must give other
        tasks a turn on every poll, and must be cancellable. The loop is bounded
        because nothing could stop it if get() did not yield.

        ## WRITTEN BY AI ##
        """
        polls = 0

        async def poll():
            nonlocal polls
            while polls < 100:
                polls += 1
                with contextlib.suppress(TimeoutError):
                    await threadless_worker.get(timeout=0)

        poller = asyncio.create_task(poll())
        await wait_until(lambda: polls > 0)
        assert polls == 1

        poller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await poller
        assert polls == 1

    @pytest.mark.regression
    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [0.0, -1.0])
    @async_timeout(10.0, hard_fail=True)
    async def test_get_without_wait_closed_buffer(self, threadless_worker, timeout):
        """
        With a timeout of 0 or less, get() must report a closed empty buffer as
        closed, as it does with a positive timeout, and not as a timeout.

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker
        await worker.buffer_receive_queue.aclose()

        with pytest.raises(culsans.QueueShutDown):
            await worker.get(timeout=timeout)

        assert worker._receive_demand == 0

    @pytest.mark.regression
    @pytest.mark.asyncio
    @async_timeout(10.0, hard_fail=True)
    async def test_get_cancelled_as_message_arrives(self, threadless_worker):
        """
        A get() that is cancelled in the event loop turn in which its message
        arrives must raise CancelledError and leave the message in the buffer.

        ## WRITTEN BY AI ##
        """
        worker = threadless_worker
        getter = asyncio.create_task(worker.get(timeout=60.0))
        await wait_until(lambda: worker.buffer_receive_queue.getting == 1)

        worker.buffer_receive_queue.put_nowait("message")
        getter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await getter

        assert worker._receive_demand == 0
        assert worker.buffer_receive_queue.get_nowait() == "message"


class TestInterProcessMessagingManagerQueue:
    """Test suite for InterProcessMessagingManagerQueue."""

    @pytest.fixture(
        params=[
            {
                "serialization": "dict",
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
            {
                "serialization": "sequence",
                "encoding": None,
                "max_pending_size": 10,
                "max_buffer_send_size": 2,
                "max_done_size": 5,
                "max_buffer_receive_size": 3,
                "worker_index": None,
            },
            {
                "serialization": None,
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
        ],
    )
    def valid_instances(self, multiprocessing_contexts, request):
        """Fixture providing test data for InterProcessMessagingManagerQueue."""
        constructor_args = request.param
        manager, context = multiprocessing_contexts
        instance = InterProcessMessagingManagerQueue(
            **constructor_args, manager=manager, poll_interval=0.01
        )
        return instance, constructor_args, manager, context

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test InterProcessMessagingManagerQueue inheritance and signatures."""
        assert issubclass(InterProcessMessagingManagerQueue, InterProcessMessaging)
        assert issubclass(InterProcessMessagingManagerQueue, InterProcessMessagingQueue)
        assert hasattr(InterProcessMessagingManagerQueue, "__init__")
        assert hasattr(InterProcessMessagingManagerQueue, "create_worker_copy")
        assert hasattr(InterProcessMessagingManagerQueue, "_send_messages_task_thread")
        assert hasattr(
            InterProcessMessagingManagerQueue, "_receive_messages_task_thread"
        )

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test InterProcessMessagingManagerQueue initialization."""
        instance, constructor_args, _, _ = valid_instances

        assert isinstance(instance, InterProcessMessagingManagerQueue)
        assert instance.worker_index == constructor_args["worker_index"]
        assert instance.max_pending_size == constructor_args["max_pending_size"]
        assert instance.max_done_size == constructor_args["max_done_size"]
        assert hasattr(instance, "pending_queue")
        assert hasattr(instance, "done_queue")
        assert instance.running is False

    @pytest.mark.smoke
    def test_create_worker_copy(self, valid_instances):
        """Test InterProcessMessagingQueue.create_worker_copy."""
        instance, _, _, _ = valid_instances
        worker_index = 42

        worker_copy = instance.create_worker_copy(worker_index)

        assert isinstance(worker_copy, InterProcessMessagingManagerQueue)
        assert worker_copy.worker_index == worker_index
        assert worker_copy.pending_queue is instance.pending_queue
        assert worker_copy.done_queue is instance.done_queue
        assert worker_copy.max_pending_size == instance.max_pending_size
        assert worker_copy.max_done_size == instance.max_done_size

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop_events_lambda",
        [
            list,
            lambda: [threading.Event()],
            lambda: [multiprocessing.Event()],
            lambda: [threading.Event(), multiprocessing.Event()],
        ],
    )
    @async_timeout(5.0)
    async def test_start_stop_lifecycle(self, valid_instances, stop_events_lambda):
        """Test InterProcessMessagingQueue start/stop lifecycle."""
        instance, _, _, _ = valid_instances
        stop_events = stop_events_lambda()

        # Initially not running
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None

        # Start should work
        await instance.start(
            send_stop_criteria=stop_events, receive_stop_criteria=stop_events
        )
        assert instance.running is True
        assert instance.send_stopped_event is not None
        assert isinstance(instance.send_stopped_event, threading.Event)
        assert instance.receive_stopped_event is not None
        assert isinstance(instance.receive_stopped_event, threading.Event)
        assert instance.shutdown_event is not None
        assert isinstance(instance.shutdown_event, threading.Event)
        assert instance.buffer_send_queue is not None
        assert isinstance(instance.buffer_send_queue, culsans.Queue)
        assert instance.buffer_receive_queue is not None
        assert isinstance(instance.buffer_receive_queue, culsans.Queue)
        assert instance.send_task is not None
        assert isinstance(instance.send_task, asyncio.Task)
        assert instance.receive_task is not None
        assert isinstance(instance.receive_task, asyncio.Task)

        # Stop should work
        if stop_events:
            for event in stop_events:
                event.set()

            await _await_lifecycle_stop(instance)

        await instance.stop()
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None


class TestInterProcessMessagingPipe:
    """Test suite for InterProcessMessagingPipe."""

    @pytest.fixture(
        params=[
            {
                "num_workers": 2,
                "serialization": "dict",
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
            {
                "num_workers": 1,
                "serialization": "sequence",
                "encoding": None,
                "max_pending_size": 10,
                "max_buffer_send_size": 2,
                "max_done_size": 5,
                "max_buffer_receive_size": 3,
                "worker_index": None,
            },
            {
                "num_workers": 1,
                "serialization": None,
                "encoding": None,
                "max_pending_size": None,
                "max_done_size": None,
                "worker_index": None,
            },
        ],
    )
    def valid_instances(self, multiprocessing_contexts, request):
        """Fixture providing test data for InterProcessMessagingPipe."""
        constructor_args = request.param
        manager, context = multiprocessing_contexts
        instance = InterProcessMessagingPipe(**constructor_args, poll_interval=0.01)
        return instance, constructor_args, manager, context

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test InterProcessMessagingPipe inheritance and signatures."""
        assert issubclass(InterProcessMessagingPipe, InterProcessMessaging)
        assert hasattr(InterProcessMessagingPipe, "__init__")
        assert hasattr(InterProcessMessagingPipe, "create_worker_copy")
        assert hasattr(InterProcessMessagingPipe, "_send_messages_task_thread")
        assert hasattr(InterProcessMessagingPipe, "_receive_messages_task_thread")

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test InterProcessMessagingPipe initialization."""
        instance, constructor_args, _, _ = valid_instances

        assert isinstance(instance, InterProcessMessagingPipe)
        assert instance.worker_index == constructor_args["worker_index"]
        assert instance.max_pending_size == constructor_args["max_pending_size"]
        assert instance.max_done_size == constructor_args["max_done_size"]
        assert instance.num_workers == constructor_args["num_workers"]
        assert hasattr(instance, "pipes")
        assert len(instance.pipes) == constructor_args["num_workers"]
        assert len(instance.pipes) == constructor_args["num_workers"]
        assert instance.running is False

    @pytest.mark.sanity
    @pytest.mark.parametrize(
        ("kwargs", "expected_error"),
        [
            ({"invalid_param": "value"}, TypeError),
            ({"num_workers": 1, "unknown_arg": "test"}, TypeError),
        ],
    )
    def test_invalid_initialization_values(self, kwargs, expected_error):
        """Test InterProcessMessagingPipe with invalid field values."""
        with pytest.raises(expected_error):
            InterProcessMessagingPipe(**kwargs)

    @pytest.mark.sanity
    def test_invalid_initialization_missing(self):
        """Test InterProcessMessagingPipe initialization without required field."""
        with pytest.raises(TypeError):
            InterProcessMessagingPipe()

    @pytest.mark.smoke
    def test_create_worker_copy(self, valid_instances):
        """Test InterProcessMessagingPipe.create_worker_copy."""
        instance, _, _, _ = valid_instances
        worker_index = 0

        worker_copy = instance.create_worker_copy(worker_index)

        assert isinstance(worker_copy, InterProcessMessagingPipe)
        assert worker_copy.worker_index == worker_index
        assert worker_copy.pipes[0] is instance.pipes[worker_index]
        assert worker_copy.max_pending_size == instance.max_pending_size
        assert worker_copy.max_done_size == instance.max_done_size
        assert worker_copy.num_workers == instance.num_workers

    @pytest.mark.smoke
    @pytest.mark.asyncio
    @async_timeout(5.0)
    async def test_start_stop_lifecycle(self, valid_instances):
        """Test InterProcessMessagingPipe start/stop lifecycle."""
        instance, _, _, _ = valid_instances
        stop_events = []

        # Initially not running
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None

        # Start should work
        await instance.start(
            send_stop_criteria=stop_events, receive_stop_criteria=stop_events
        )
        assert instance.running is True
        assert instance.send_stopped_event is not None
        assert isinstance(instance.send_stopped_event, threading.Event)
        assert instance.receive_stopped_event is not None
        assert isinstance(instance.receive_stopped_event, threading.Event)
        assert instance.shutdown_event is not None
        assert isinstance(instance.shutdown_event, threading.Event)
        assert instance.buffer_send_queue is not None
        assert isinstance(instance.buffer_send_queue, culsans.Queue)
        assert instance.buffer_receive_queue is not None
        assert isinstance(instance.buffer_receive_queue, culsans.Queue)
        assert instance.send_task is not None
        assert isinstance(instance.send_task, asyncio.Task)
        assert instance.receive_task is not None
        assert isinstance(instance.receive_task, asyncio.Task)

        # Stop should work
        await instance.stop()
        assert instance.running is False
        assert instance.send_stopped_event is None
        assert instance.receive_stopped_event is None
        assert instance.shutdown_event is None
        assert instance.buffer_send_queue is None
        assert instance.buffer_receive_queue is None
        assert instance.send_task is None
        assert instance.receive_task is None
