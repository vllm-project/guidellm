import inspect
import random
import time
from abc import ABC
from typing import Protocol

import pytest
from pydantic import ValidationError

from guidellm.scheduler import (
    Constraint,
    ConstraintInitializer,
    ConstraintsInitializerFactory,
    MaxDurationConstraint,
    MaxErrorRateConstraint,
    MaxErrorsConstraint,
    MaxGlobalErrorRateConstraint,
    MaxNumberConstraint,
    MinNumberConstraint,
    PydanticConstraintInitializer,
    SchedulerProgress,
    SchedulerState,
    SchedulerUpdateAction,
    SerializableConstraintInitializer,
    UnserializableConstraintInitializer,
)
from guidellm.schemas import RequestInfo, StandardBaseModel
from guidellm.schemas.scheduler import (
    ConstraintArgs,
    MaxDurationConstraintArgs,
    MaxErrorRateConstraintArgs,
    MaxErrorsConstraintArgs,
    MaxGlobalErrorRateConstraintArgs,
    MaxRequestsConstraintArgs,
    MinRequestsConstraintArgs,
)
from guidellm.utils.mixins import InfoMixin


class TestConstraint:
    """Test the Constraint protocol."""

    @pytest.mark.smoke
    def test_is_protocol(self):
        """Test that Constraint is a protocol and runtime checkable."""
        assert issubclass(Constraint, Protocol)
        assert hasattr(Constraint, "_is_protocol")
        assert Constraint._is_protocol is True
        assert hasattr(Constraint, "_is_runtime_protocol")
        assert Constraint._is_runtime_protocol is True

    @pytest.mark.smoke
    def test_protocol_method_signature(self):
        """Test that the Constraint protocol has the correct method signature."""
        call_method = Constraint.__call__
        sig = inspect.signature(call_method)

        expected_params = ["self", "state", "request"]
        assert list(sig.parameters.keys()) == expected_params

        params = sig.parameters
        assert "state" in params
        assert "request" in params

    @pytest.mark.smoke
    def test_runtime_is_constraint(self):
        """Test that Constraint can be checked at runtime using isinstance."""

        class ValidConstraint:
            def __call__(
                self,
                state: SchedulerState,
                request: RequestInfo,
            ) -> SchedulerUpdateAction:
                return SchedulerUpdateAction()

        valid_instance = ValidConstraint()
        assert isinstance(valid_instance, Constraint)

        class InvalidConstraint:
            pass

        invalid_instance = InvalidConstraint()
        assert not isinstance(invalid_instance, Constraint)

    @pytest.mark.smoke
    def test_runtime_is_not_intializer(self):
        """
        Test that a class not implementing the ConstraintInitializer
        protocol is not recognized as such.
        """

        class ValidConstraint:
            def __call__(
                self,
                state: SchedulerState,
                request: RequestInfo,
            ) -> SchedulerUpdateAction:
                return SchedulerUpdateAction()

        not_initializer_instance = ValidConstraint()
        assert not isinstance(not_initializer_instance, ConstraintInitializer)


class TestConstraintInitializer:
    """Test the ConstraintInitializer protocol."""

    @pytest.mark.smoke
    def test_is_protocol(self):
        """Test that ConstraintInitializer is a protocol and runtime checkable."""
        assert issubclass(ConstraintInitializer, Protocol)
        assert hasattr(ConstraintInitializer, "_is_protocol")
        assert ConstraintInitializer._is_protocol is True
        assert hasattr(ConstraintInitializer, "_is_runtime_protocol")
        assert ConstraintInitializer._is_runtime_protocol is True

    @pytest.mark.smoke
    def test_protocol_method_signature(self):
        """Test that ConstraintInitializer protocol has correct method signature."""
        create_constraint_method = ConstraintInitializer.create_constraint
        sig = inspect.signature(create_constraint_method)

        expected_params = ["self", "kwargs"]
        assert list(sig.parameters.keys()) == expected_params
        kwargs_param = sig.parameters["kwargs"]
        assert kwargs_param.kind == kwargs_param.VAR_KEYWORD

    @pytest.mark.smoke
    def test_runtime_is_initializer(self):
        """Test that ConstraintInitializer can be checked at runtime."""

        class ValidInitializer:
            def create_constraint(self, **kwargs) -> Constraint:
                class SimpleConstraint:
                    def __call__(
                        self,
                        state: SchedulerState,
                        request: RequestInfo,
                    ) -> SchedulerUpdateAction:
                        return SchedulerUpdateAction()

                return SimpleConstraint()

        valid_instance = ValidInitializer()
        assert isinstance(valid_instance, ConstraintInitializer)

    @pytest.mark.smoke
    def test_runtime_is_not_constraint(self):
        """
        Test that a class not implementing the Constraint protocol
        is not recognized as such.
        """

        class ValidInitializer:
            def create_constraint(self, **kwargs) -> Constraint:
                class SimpleConstraint:
                    def __call__(
                        self,
                        state: SchedulerState,
                        request: RequestInfo,
                    ) -> SchedulerUpdateAction:
                        return SchedulerUpdateAction()

                return SimpleConstraint()

        not_constraint_instance = ValidInitializer()
        assert not isinstance(not_constraint_instance, Constraint)


class TestSerializableConstraintInitializer:
    """Test the SerializableConstraintInitializer protocol."""

    @pytest.mark.smoke
    def test_is_protocol(self):
        """Test SerializableConstraintInitializer is a protocol and checkable."""
        assert issubclass(SerializableConstraintInitializer, Protocol)
        assert hasattr(SerializableConstraintInitializer, "_is_protocol")
        assert SerializableConstraintInitializer._is_protocol is True
        assert hasattr(SerializableConstraintInitializer, "_is_runtime_protocol")
        assert SerializableConstraintInitializer._is_runtime_protocol is True

    @pytest.mark.smoke
    def test_protocol_method_signatures(self):
        """Test SerializableConstraintInitializer protocol has correct signatures."""
        methods = [
            "model_validate",
            "model_dump",
            "create_constraint",
        ]

        for method_name in methods:
            assert hasattr(SerializableConstraintInitializer, method_name)

    @pytest.mark.smoke
    def test_runtime_is_serializable_initializer(self):
        """Test that SerializableConstraintInitializer can be checked at runtime."""

        class ValidSerializableInitializer:
            @classmethod
            def model_validate(cls, **kwargs):
                return cls()

            def model_dump(self):
                return {}

            def create_constraint(self, **kwargs):
                class SimpleConstraint:
                    def __call__(self, state, request):
                        return SchedulerUpdateAction()

                return SimpleConstraint()

        valid_instance = ValidSerializableInitializer()
        assert isinstance(valid_instance, SerializableConstraintInitializer)


class TestPydanticConstraintInitializer:
    """Test the PydanticConstraintInitializer implementation."""

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test PydanticConstraintInitializer inheritance and abstract methods."""
        assert issubclass(PydanticConstraintInitializer, StandardBaseModel)
        assert issubclass(PydanticConstraintInitializer, ABC)
        assert issubclass(PydanticConstraintInitializer, InfoMixin)

    @pytest.mark.smoke
    def test_abstract_methods(self):
        """Test that PydanticConstraintInitializer has required abstract methods."""
        abstract_methods = PydanticConstraintInitializer.__abstractmethods__
        expected_methods = {"create_constraint"}
        assert abstract_methods == expected_methods

    @pytest.mark.sanity
    def test_cannot_instantiate_directly(self):
        """Test that PydanticConstraintInitializer cannot be instantiated directly."""
        with pytest.raises(TypeError):
            PydanticConstraintInitializer(type_="test")


class TestUnserializableConstraintInitializer:
    """Test the UnserializableConstraintInitializer implementation."""

    @pytest.fixture(
        params=[
            {"orig_info": {}},
            {"orig_info": {"class": "SomeClass", "module": "some.module"}},
        ]
    )
    def valid_instances(self, request):
        """Fixture providing test data for UnserializableConstraintInitializer."""
        constructor_args = request.param
        instance = UnserializableConstraintInitializer(**constructor_args)
        return instance, constructor_args

    @pytest.mark.smoke
    def test_class_signatures(self):
        """Test UnserializableConstraintInitializer inheritance."""
        assert issubclass(
            UnserializableConstraintInitializer, PydanticConstraintInitializer
        )

    @pytest.mark.smoke
    def test_initialization(self, valid_instances):
        """Test UnserializableConstraintInitializer initialization."""
        instance, constructor_args = valid_instances
        assert isinstance(instance, UnserializableConstraintInitializer)
        assert instance.type_ == "unserializable"
        assert instance.orig_info == constructor_args["orig_info"]

    @pytest.mark.sanity
    def test_create_constraint_raises(self, valid_instances):
        """Test that create_constraint raises RuntimeError."""
        instance, _ = valid_instances
        with pytest.raises(
            RuntimeError, match="Cannot create constraint from unserializable"
        ):
            instance.create_constraint()

    @pytest.mark.sanity
    def test_call_raises(self, valid_instances):
        """Test that calling constraint raises RuntimeError."""
        instance, _ = valid_instances
        state = SchedulerState(node_id=0, num_processes=1, start_scheduling_time=0.0)
        request = RequestInfo(
            request_id="test_request",
            status="pending",
            scheduler_node_id=0,
            scheduler_process_id=1,
            scheduler_start_time=0.0,
        )

        with pytest.raises(
            RuntimeError, match="Cannot invoke unserializable constraint"
        ):
            instance(state, request)

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test UnserializableConstraintInitializer serialization/deserialization."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        assert data["type_"] == "unserializable"
        assert data["orig_info"] == constructor_args["orig_info"]

        reconstructed = UnserializableConstraintInitializer.model_validate(data)
        assert reconstructed.type_ == instance.type_
        assert reconstructed.orig_info == instance.orig_info


class TestMaxNumberConstraint:
    """Test the MaxNumberConstraint implementation."""

    @pytest.fixture(params=[{"count": 100}, {"count": 50.5}, {"count": 1}])
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MaxNumberConstraint(
            args=MaxRequestsConstraintArgs(**constructor_args)
        )

        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MaxNumberConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """Test MaxNumberConstraint satisfies the ConstraintInitializer protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """Test that MaxNumberConstraint can be initialized with valid parameters."""
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MaxNumberConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MaxNumberConstraint()
        with pytest.raises(ValidationError):
            MaxNumberConstraint(args=MaxRequestsConstraintArgs(count=-1))
        with pytest.raises(ValidationError):
            MaxNumberConstraint(args=MaxRequestsConstraintArgs(count=0))
        with pytest.raises(ValidationError):
            MaxNumberConstraint(args=MaxRequestsConstraintArgs(count="invalid"))

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions and progress"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        for num_requests in range(0, int(constructor_args["count"]) * 2 + 1, 1):
            state = SchedulerState(
                start_scheduling_time=start_time,
                created_requests=num_requests,
                processed_requests=num_requests,
                errored_requests=0,
            )
            request_info = RequestInfo(
                request_id="test", status="completed", created_at=start_time
            )

            action = instance(state, request_info)
            assert isinstance(action, SchedulerUpdateAction)

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MaxNumberConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MaxNumberConstraint.model_validate(data)
        assert reconstructed.args.count == instance.args.count

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint_functionality(self, valid_instances):
        """Test the constraint initializer functionality."""
        instance, constructor_args = valid_instances

        constraint = instance.create_constraint()
        assert isinstance(constraint, MaxNumberConstraint)
        assert constraint.args.count == constructor_args["count"]

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MaxNumberConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MaxNumberConstraint)
        assert constraint is not instance  # Should return a copy
        assert constraint.args.count == instance.args.count
        assert instance.current_index == original_index + 1  # Original is incremented
        assert constraint.current_index == original_index + 1  # Copy has incremented

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MaxNumberConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("max_requests")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "max_requests"
        )
        assert registered_class == MaxNumberConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MaxRequestsConstraintArgs(count=100)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MaxNumberConstraint)
        assert initializer.args.count == 100

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MaxNumberConstraint(args=MaxRequestsConstraintArgs(count=75))
        resolved = ConstraintsInitializerFactory.resolve({"max_requests": instance})
        assert isinstance(resolved["max_requests"], MaxNumberConstraint)


class TestMinNumberConstraint:
    """Test the MinNumberConstraint implementation."""

    @pytest.fixture(params=[{"count": 100}, {"count": 50.5}, {"count": 1}])
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MinNumberConstraint(
            args=MinRequestsConstraintArgs(**constructor_args)
        )

        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MinNumberConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """Test MinNumberConstraint satisfies the ConstraintInitializer protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """Test that MinNumberConstraint can be initialized with valid parameters."""
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MinNumberConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MinNumberConstraint()
        with pytest.raises(ValidationError):
            MinNumberConstraint(args=MinRequestsConstraintArgs(count=-1))
        with pytest.raises(ValidationError):
            MinNumberConstraint(args=MinRequestsConstraintArgs(count=0))
        with pytest.raises(ValidationError):
            MinNumberConstraint(args=MinRequestsConstraintArgs(count="invalid"))

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions and progress"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        for num_requests in range(0, int(constructor_args["count"]) * 2 + 1, 1):
            state = SchedulerState(
                start_scheduling_time=start_time,
                created_requests=num_requests,
                processed_requests=num_requests,
                errored_requests=0,
            )
            request_info = RequestInfo(
                request_id="test", status="completed", created_at=start_time
            )

            action = instance(state, request_info)
            assert isinstance(action, SchedulerUpdateAction)

    @pytest.mark.regression
    def test_continues_queuing_when_created_exceeded_but_processed_not(self):
        """Queuing continues when created exceeds count but processed has not.

        ## WRITTEN BY AI ##
        """
        constraint = MinNumberConstraint(args=MinRequestsConstraintArgs(count=10))
        state = SchedulerState(
            start_scheduling_time=time.time(),
            created_requests=15,
            processed_requests=5,
        )
        request_info = RequestInfo(
            request_id="test", status="completed", created_at=time.time()
        )

        action = constraint(state, request_info)
        assert action.request_queuing == "continue"
        assert action.request_processing == "continue"

    @pytest.mark.regression
    def test_stops_when_processed_exceeded(self):
        """Queuing and processing stop when processed requests reach the count.

        ## WRITTEN BY AI ##
        """
        constraint = MinNumberConstraint(args=MinRequestsConstraintArgs(count=10))
        state = SchedulerState(
            start_scheduling_time=time.time(),
            created_requests=15,
            processed_requests=15,
        )
        request_info = RequestInfo(
            request_id="test", status="completed", created_at=time.time()
        )

        action = constraint(state, request_info)
        assert action.request_queuing == "stop"
        assert action.request_processing == "stop_local"

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MinNumberConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MinNumberConstraint.model_validate(data)
        assert reconstructed.args.count == instance.args.count

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint_functionality(self, valid_instances):
        """Test the constraint initializer functionality."""
        instance, constructor_args = valid_instances

        constraint = instance.create_constraint()
        assert isinstance(constraint, MinNumberConstraint)
        assert constraint.args.count == constructor_args["count"]

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MinNumberConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MinNumberConstraint)
        assert constraint is not instance  # Should return a copy
        assert constraint.args.count == instance.args.count
        assert instance.current_index == original_index + 1  # Original is incremented
        assert constraint.current_index == original_index + 1  # Copy has incremented

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MinNumberConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("min_requests")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "min_requests"
        )
        assert registered_class == MinNumberConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MinRequestsConstraintArgs(count=100)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MinNumberConstraint)
        assert initializer.args.count == 100

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MinNumberConstraint(args=MinRequestsConstraintArgs(count=75))
        resolved = ConstraintsInitializerFactory.resolve({"min_requests": instance})
        assert isinstance(resolved["min_requests"], MinNumberConstraint)


class TestMaxDurationConstraint:
    """Test the MaxDurationConstraint implementation."""

    @pytest.mark.regression
    @pytest.mark.parametrize(
        ("start_requests_time", "expected_start"),
        [(None, -5.0), (0.0, 0.0), (20.0, 20.0)],
    )
    def test_duration_uses_effective_start(
        self, mocker, start_requests_time, expected_start
    ):
        """
        Stop at the duration budget measured from the effective benchmark start.

        ## WRITTEN BY AI ##
        """
        constraint = MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds=10))
        state = SchedulerState(
            start_scheduling_time=-5.0, start_requests_time=start_requests_time
        )
        mocker.patch(
            "guidellm.scheduler.constraints.request.time.time",
            side_effect=[expected_start + 9.0, expected_start + 10.0],
        )

        running = constraint(state, None)
        assert running.request_processing == "continue"
        assert running.progress.remaining_duration == 1.0
        assert running.progress.stop_time is None
        assert running.metadata["start_time"] == expected_start

        stopped = constraint(state, None)
        assert stopped.request_processing == "stop_local"
        assert stopped.progress.remaining_duration == 0.0
        assert stopped.progress.stop_time == expected_start + 10.0

    @pytest.fixture(params=[{"seconds": 2.0}, {"seconds": 1}, {"seconds": 0.5}])
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MaxDurationConstraint(
            args=MaxDurationConstraintArgs(**constructor_args)
        )
        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MaxDurationConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """
        Test that MaxDurationConstraint also satisfies
        the ConstraintInitializer protocol.
        """
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """Test that MaxDurationConstraint can be initialized with valid parameters."""
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MaxDurationConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MaxDurationConstraint()
        with pytest.raises(ValidationError):
            MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds=-1))
        with pytest.raises(ValidationError):
            MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds=0))
        with pytest.raises(ValidationError):
            MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds="invalid"))

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions and progress through a time loop"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        max_duration = constructor_args["seconds"]
        sleep_interval = max_duration * 0.05
        target_duration = max_duration * 1.5

        elapsed = 0.0
        step = 0

        while elapsed <= target_duration:
            state = SchedulerState(
                node_id=0,
                num_processes=1,
                start_scheduling_time=start_time,
                created_requests=step + 1,
                processed_requests=step,
            )
            request = RequestInfo(
                request_id=f"test-{step}",
                status="completed",
                scheduler_node_id=0,
                scheduler_process_id=0,
                scheduler_start_time=start_time,
            )

            action = instance(state, request)
            assert isinstance(action, SchedulerUpdateAction)

            duration_exceeded = elapsed >= max_duration

            if not duration_exceeded:
                assert action.request_queuing == "continue"
                assert action.request_processing == "continue"
            else:
                assert action.request_queuing == "stop"
                assert action.request_processing == "stop_local"
            assert isinstance(action.metadata, dict)
            assert action.metadata["max_duration"] == max_duration
            assert action.metadata["elapsed_time"] == pytest.approx(elapsed, abs=0.05)
            assert action.metadata["duration_exceeded"] == duration_exceeded
            assert action.metadata["start_time"] == start_time

            assert isinstance(action.progress, SchedulerProgress)
            expected_remaining_fraction = max(0.0, 1.0 - elapsed / max_duration)
            expected_remaining_duration = max(0.0, max_duration - elapsed)
            assert action.progress.remaining_fraction == pytest.approx(
                expected_remaining_fraction, abs=0.1
            )
            assert action.progress.remaining_duration == pytest.approx(
                expected_remaining_duration, abs=0.1
            )
            time.sleep(sleep_interval)
            elapsed = time.time() - start_time
            step += 1

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MaxDurationConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MaxDurationConstraint.model_validate(data)
        assert reconstructed.args.seconds == instance.args.seconds

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint_functionality(self, valid_instances):
        """Test the constraint initializer functionality."""
        instance, constructor_args = valid_instances

        constraint = instance.create_constraint()
        assert isinstance(constraint, MaxDurationConstraint)
        assert constraint.args.seconds == constructor_args["seconds"]

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MaxDurationConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MaxDurationConstraint)
        assert constraint is not instance  # Should return a copy
        assert constraint.args.seconds == instance.args.seconds
        assert instance.current_index == original_index + 1  # Original is incremented
        assert constraint.current_index == original_index + 1  # Copy has incremented

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MaxDurationConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("max_duration")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "max_duration"
        )
        assert registered_class == MaxDurationConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MaxDurationConstraintArgs(seconds=60.0)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MaxDurationConstraint)
        assert initializer.args.seconds == 60.0

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds=45.0))
        resolved = ConstraintsInitializerFactory.resolve({"max_duration": instance})
        assert isinstance(resolved["max_duration"], MaxDurationConstraint)


class TestMaxErrorsConstraint:
    """Test the MaxErrorsConstraint implementation."""

    @pytest.fixture(params=[{"count": 10}, {"count": 5.5}, {"count": 1}])
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MaxErrorsConstraint(args=MaxErrorsConstraintArgs(**constructor_args))
        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MaxErrorsConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """
        Test that MaxErrorsConstraint also satisfies
        the ConstraintInitializer protocol.
        """
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """Test that MaxErrorsConstraint can be initialized with valid parameters."""
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MaxErrorsConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MaxErrorsConstraint()
        with pytest.raises(ValidationError):
            MaxErrorsConstraint(args=MaxErrorsConstraintArgs(count=-1))
        with pytest.raises(ValidationError):
            MaxErrorsConstraint(args=MaxErrorsConstraintArgs(count=0))
        with pytest.raises(ValidationError):
            MaxErrorsConstraint(args=MaxErrorsConstraintArgs(count="invalid"))

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        for num_errors in range(int(constructor_args["count"] * 2)):
            created_requests = (num_errors + 1) * 2
            processed_requests = num_errors + 1
            state = SchedulerState(
                node_id=0,
                num_processes=1,
                start_scheduling_time=start_time,
                created_requests=created_requests,
                processed_requests=processed_requests,
                errored_requests=num_errors,
            )
            request = RequestInfo(
                request_id=f"test-{num_errors}",
                status="completed",
                scheduler_node_id=0,
                scheduler_process_id=0,
                scheduler_start_time=start_time,
            )
            action = instance(state, request)
            assert isinstance(action, SchedulerUpdateAction)
            errors_exceeded = num_errors >= constructor_args["count"]
            if not errors_exceeded:
                assert action.request_queuing == "continue"
                assert action.request_processing == "continue"
            else:
                assert action.request_queuing == "stop"
                assert action.request_processing == "stop_all"

            assert isinstance(action.metadata, dict)
            expected_metadata = {
                "max_errors": constructor_args["count"],
                "errors_exceeded": errors_exceeded,
                "current_errors": num_errors,
            }
            # Note: metadata may have additional fields like stop_time
            for key, value in expected_metadata.items():
                assert action.metadata[key] == value

            assert isinstance(action.progress, SchedulerProgress)

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MaxErrorsConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MaxErrorsConstraint.model_validate(data)
        assert reconstructed.args.count == instance.args.count

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MaxErrorsConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MaxErrorsConstraint)
        assert constraint is not instance
        assert constraint.args.count == instance.args.count
        assert instance.current_index == original_index + 1
        assert constraint.current_index == original_index + 1

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MaxErrorsConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("max_errors")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "max_errors"
        )
        assert registered_class == MaxErrorsConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MaxErrorsConstraintArgs(count=10)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MaxErrorsConstraint)
        assert initializer.args.count == 10

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MaxErrorsConstraint(args=MaxErrorsConstraintArgs(count=3))
        resolved = ConstraintsInitializerFactory.resolve({"max_errors": instance})
        assert isinstance(resolved["max_errors"], MaxErrorsConstraint)


class TestMaxErrorRateConstraint:
    """Test the MaxErrorRateConstraint implementation."""

    @pytest.fixture(
        params=[
            {"rate": 0.1, "window": 40},
            {"rate": 0.5, "window": 50},
            {"rate": 0.05, "window": 55},
        ]
    )
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MaxErrorRateConstraint(
            args=MaxErrorRateConstraintArgs(**constructor_args)
        )
        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MaxErrorRateConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """
        Test that MaxErrorRateConstraint also satisfies
        the ConstraintInitializer protocol.
        """
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """Test that MaxErrorRateConstraint can be initialized with valid parameters."""
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MaxErrorRateConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint()
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint(args=MaxErrorRateConstraintArgs(rate=0))
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint(args=MaxErrorRateConstraintArgs(rate=-1))
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint(args=MaxErrorRateConstraintArgs(rate=1.5))
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint(args=MaxErrorRateConstraintArgs(rate=0.5, window=0))
        with pytest.raises(ValidationError):
            MaxErrorRateConstraint(args=MaxErrorRateConstraintArgs(rate="invalid"))

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions with sliding window behavior"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        max_error_rate = constructor_args["rate"]
        window_size = constructor_args["window"]
        safety_factor = 1.5
        total_errors = 0
        error_window = []

        for request_num in range(window_size * 2):
            error_probability = max_error_rate * safety_factor

            if random.random() < error_probability:
                total_errors += 1
                status = "errored"
                error_window.append(1)
            else:
                status = "completed"
                error_window.append(0)
            error_window = (
                error_window[-window_size:]
                if len(error_window) > window_size
                else error_window
            )

            state = SchedulerState(
                node_id=0,
                num_processes=1,
                start_scheduling_time=start_time,
                created_requests=request_num + 1,
                processed_requests=request_num + 1,
            )
            request = RequestInfo(
                request_id=f"test-{request_num}",
                status=status,
                scheduler_node_id=0,
                scheduler_process_id=0,
                scheduler_start_time=start_time,
            )

            action = instance(state, request)
            assert isinstance(action, SchedulerUpdateAction)
            error_count = sum(instance.error_window)
            processed_requests = state.processed_requests
            exceeded_min_processed = processed_requests >= window_size
            current_error_rate = (
                error_count / float(min(processed_requests, window_size))
                if processed_requests > 0
                else 0.0
            )
            exceeded_error_rate = current_error_rate >= max_error_rate
            should_stop = exceeded_min_processed and exceeded_error_rate
            expected_queuing = "stop" if should_stop else "continue"
            expected_processing = "stop_all" if should_stop else "continue"

            assert action.request_queuing == expected_queuing
            assert action.request_processing == expected_processing
            assert isinstance(action.metadata, dict)
            assert action.metadata["max_error_rate"] == max_error_rate
            assert action.metadata["window_size"] == window_size
            assert action.metadata["error_count"] == error_count
            assert action.metadata["current_error_rate"] == current_error_rate
            assert action.metadata["exceeded_error_rate"] == exceeded_error_rate

            assert isinstance(action.progress, SchedulerProgress)

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MaxErrorRateConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MaxErrorRateConstraint.model_validate(data)
        assert reconstructed.args.rate == instance.args.rate
        assert reconstructed.args.window == instance.args.window

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MaxErrorRateConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MaxErrorRateConstraint)
        assert constraint is not instance  # Should return a copy
        assert constraint.args.rate == instance.args.rate
        assert constraint.args.window == instance.args.window
        assert instance.current_index == original_index + 1  # Original is incremented
        assert constraint.current_index == original_index + 1  # Copy has incremented

    @pytest.mark.sanity
    def test_create_constraint_isolates_error_window_across_runs(self):
        """
        Give each derived constraint its own empty window across multi-run suites.

        ## WRITTEN BY AI ##
        """
        initializer = MaxErrorRateConstraint(
            args=MaxErrorRateConstraintArgs(rate=0.5, window=2)
        )
        run1 = initializer.create_constraint()
        assert isinstance(run1, MaxErrorRateConstraint)

        errored_info = RequestInfo(request_id="r1", status="errored")
        run1(SchedulerState(processed_requests=1, errored_requests=1), errored_info)
        action1 = run1(
            SchedulerState(processed_requests=2, errored_requests=2),
            RequestInfo(request_id="r2", status="errored"),
        )
        assert action1.request_queuing == "stop"

        run2 = initializer.create_constraint()
        assert isinstance(run2, MaxErrorRateConstraint)
        assert initializer.error_window == []
        assert run2.error_window == []
        assert run2.error_window is not run1.error_window

        action2 = run2(
            SchedulerState(processed_requests=2, errored_requests=0),
            RequestInfo(request_id="r3", status="completed"),
        )
        assert action2.request_queuing == "continue"
        assert action2.metadata["error_count"] == 0
        assert action2.metadata["current_error_rate"] == 0.0

    @pytest.mark.sanity
    def test_stop_time_propagated_to_progress(self):
        """
        Record the triggering request end time on SchedulerProgress on stop.

        ## WRITTEN BY AI ##
        """
        constraint = MaxErrorRateConstraint(
            args=MaxErrorRateConstraintArgs(rate=0.5, window=2)
        ).create_constraint()
        r1 = RequestInfo(request_id="p1", status="errored")
        r1.timings.request_end = 10.0
        constraint(SchedulerState(processed_requests=1, errored_requests=1), r1)

        r2 = RequestInfo(request_id="p2", status="errored")
        r2.timings.request_end = 42.0
        action = constraint(
            SchedulerState(processed_requests=2, errored_requests=2), r2
        )

        assert action.request_queuing == "stop"
        assert action.metadata["stop_time"] == 42.0
        assert action.progress is not None
        assert action.progress.stop_time == 42.0

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MaxErrorRateConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("max_error_rate")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "max_error_rate"
        )
        assert registered_class == MaxErrorRateConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MaxErrorRateConstraintArgs(rate=0.1, window=50)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MaxErrorRateConstraint)
        assert initializer.args.rate == 0.1
        assert initializer.args.window == 50

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MaxErrorRateConstraint(
            args=MaxErrorRateConstraintArgs(rate=0.2, window=25)
        )
        resolved = ConstraintsInitializerFactory.resolve({"max_error_rate": instance})
        assert isinstance(resolved["max_error_rate"], MaxErrorRateConstraint)


class TestMaxGlobalErrorRateConstraint:
    """Test the MaxGlobalErrorRateConstraint implementation."""

    @pytest.fixture(
        params=[
            {"rate": 0.1, "minimum": 50},
            {"rate": 0.2, "minimum": 100},
            {"rate": 0.05, "minimum": 31},
        ]
    )
    def valid_instances(self, request):
        constructor_args = request.param
        instance = MaxGlobalErrorRateConstraint(
            args=MaxGlobalErrorRateConstraintArgs(**constructor_args)
        )
        return instance, constructor_args

    @pytest.mark.smoke
    def test_is_constraint_protocol(self, valid_instances):
        """Test that MaxGlobalErrorRateConstraint satisfies the Constraint protocol."""
        constraint, _ = valid_instances
        assert isinstance(constraint, Constraint)

    @pytest.mark.smoke
    def test_is_constraint_initializer_protocol(self, valid_instances):
        """
        Test that MaxGlobalErrorRateConstraint also satisfies
        the ConstraintInitializer protocol.
        """
        constraint, _ = valid_instances
        assert isinstance(constraint, ConstraintInitializer)

    @pytest.mark.smoke
    def test_initialization_valid(self, valid_instances):
        """
        Test that MaxGlobalErrorRateConstraint can be initialized
        with valid parameters.
        """
        instance, constructor_args = valid_instances

        for key, value in constructor_args.items():
            assert hasattr(instance.args, key)
            assert getattr(instance.args, key) == value

    @pytest.mark.sanity
    def test_initialization_invalid(self):
        """Test that MaxGlobalErrorRateConstraint rejects invalid parameters."""
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint()
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint(args=MaxGlobalErrorRateConstraintArgs(rate=0))
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint(args=MaxGlobalErrorRateConstraintArgs(rate=-1))
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint(
                args=MaxGlobalErrorRateConstraintArgs(rate=1.5)
            )
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint(
                args=MaxGlobalErrorRateConstraintArgs(rate=0.5, minimum=0)
            )
        with pytest.raises(ValidationError):
            MaxGlobalErrorRateConstraint(
                args=MaxGlobalErrorRateConstraintArgs(rate="invalid")
            )

    @pytest.mark.smoke
    def test_constraint_functionality(self, valid_instances):
        """Test constraint returns correct actions based on global error rate"""
        instance, constructor_args = valid_instances
        start_time = time.time()

        max_error_rate = constructor_args["rate"]
        min_processed = constructor_args["minimum"]
        safety_factor = 1.5
        total_requests = min_processed * 2
        total_errors = 0

        for request_num in range(total_requests):
            error_probability = max_error_rate * safety_factor

            if random.random() < error_probability:
                total_errors += 1
                status = "errored"
            else:
                status = "completed"

            processed_requests = request_num + 1

            state = SchedulerState(
                node_id=0,
                num_processes=1,
                start_scheduling_time=start_time,
                created_requests=processed_requests + 10,
                processed_requests=processed_requests,
                errored_requests=total_errors,
            )
            request = RequestInfo(
                request_id=f"test-{request_num}",
                status=status,
                scheduler_node_id=0,
                scheduler_process_id=0,
                scheduler_start_time=start_time,
            )

            action = instance(state, request)
            assert isinstance(action, SchedulerUpdateAction)

            exceeded_min_processed = processed_requests >= min_processed
            error_rate = (
                total_errors / float(processed_requests)
                if processed_requests > 0
                else 0.0
            )
            exceeded_error_rate = error_rate >= max_error_rate
            should_stop = exceeded_min_processed and exceeded_error_rate

            expected_queuing = "stop" if should_stop else "continue"
            expected_processing = "stop_all" if should_stop else "continue"

            assert action.request_queuing == expected_queuing
            assert action.request_processing == expected_processing

            assert isinstance(action.metadata, dict)
            expected_metadata = {
                "max_error_rate": max_error_rate,
                "min_processed": min_processed,
                "processed_requests": processed_requests,
                "errored_requests": total_errors,
                "error_rate": error_rate,
                "exceeded_min_processed": exceeded_min_processed,
                "exceeded_error_rate": exceeded_error_rate,
            }
            # Note: metadata may have additional fields like stop_time and exceeded
            for key, value in expected_metadata.items():
                assert action.metadata[key] == value

            # Error constraints don't provide progress information
            assert isinstance(action.progress, SchedulerProgress)

    @pytest.mark.smoke
    def test_marshalling(self, valid_instances):
        """Test that MaxGlobalErrorRateConstraint can be serialized and deserialized."""
        instance, constructor_args = valid_instances

        data = instance.model_dump()
        for key, value in constructor_args.items():
            assert data["args"][key] == value

        reconstructed = MaxGlobalErrorRateConstraint.model_validate(data)
        assert reconstructed.args.rate == instance.args.rate
        assert reconstructed.args.minimum == instance.args.minimum

        for key, value in constructor_args.items():
            assert getattr(reconstructed.args, key) == value

    @pytest.mark.smoke
    def test_create_constraint(self, valid_instances):
        """Test MaxGlobalErrorRateConstraint.create_constraint method."""
        instance, constructor_args = valid_instances
        original_index = instance.current_index
        constraint = instance.create_constraint()

        assert isinstance(constraint, MaxGlobalErrorRateConstraint)
        assert constraint is not instance  # Should return a copy
        assert constraint.args.rate == instance.args.rate
        assert constraint.args.minimum == instance.args.minimum
        assert instance.current_index == original_index + 1  # Original is incremented
        assert constraint.current_index == original_index + 1  # Copy has incremented

    @pytest.mark.smoke
    def test_factory_registration(self):
        """Test MaxGlobalErrorRateConstraint is properly registered.

        ## WRITTEN BY AI ##
        """
        assert ConstraintsInitializerFactory.is_registered("max_global_error_rate")
        registered_class = ConstraintsInitializerFactory.get_registered_object(
            "max_global_error_rate"
        )
        assert registered_class == MaxGlobalErrorRateConstraint

    @pytest.mark.smoke
    def test_factory_creation(self):
        """Test factory creation using the registered name.

        ## WRITTEN BY AI ##
        """
        args = MaxGlobalErrorRateConstraintArgs(rate=0.1, minimum=50)
        initializer = ConstraintsInitializerFactory.create(args)
        assert isinstance(initializer, MaxGlobalErrorRateConstraint)
        assert initializer.args.rate == 0.1
        assert initializer.args.minimum == 50

    @pytest.mark.smoke
    def test_factory_resolve_methods(self):
        """Test factory resolve methods with initializer instances.

        ## WRITTEN BY AI ##
        """
        instance = MaxGlobalErrorRateConstraint(
            args=MaxGlobalErrorRateConstraintArgs(rate=0.15, minimum=75)
        )
        resolved = ConstraintsInitializerFactory.resolve(
            {"max_global_error_rate": instance}
        )
        assert isinstance(
            resolved["max_global_error_rate"], MaxGlobalErrorRateConstraint
        )


class TestConstraintsInitializerFactory:
    """Test the ConstraintsInitializerFactory implementation."""

    @pytest.mark.sanity
    def test_unregistered_key_fails(self):
        """Test that unregistered keys raise ValueError."""
        unregistered_key = "nonexistent_constraint"
        assert not ConstraintsInitializerFactory.is_registered(unregistered_key)

        # Create a mock args with an unregistered kind
        class FakeArgs(ConstraintArgs):
            kind: str = unregistered_key

        with pytest.raises(
            ValueError, match=f"Unknown constraint discriminator: {unregistered_key}"
        ):
            ConstraintsInitializerFactory.create(FakeArgs(kind=unregistered_key))

    @pytest.mark.sanity
    def test_resolve_with_invalid_type(self):
        """Test that resolve raises TypeError for unsupported value types."""
        invalid_spec = {
            "max_requests": {"count": 100},  # raw dicts are no longer supported
        }

        with pytest.raises(TypeError, match="unsupported value type"):
            ConstraintsInitializerFactory.resolve(invalid_spec)

    @pytest.mark.smoke
    def test_functional_constraint_creation(self):
        """Test that created constraints are functionally correct."""
        args = MaxRequestsConstraintArgs(count=10)
        initializer = ConstraintsInitializerFactory.create(args)
        constraint = initializer.create_constraint()

        start_time = time.time()
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=start_time,
            created_requests=5,
            processed_requests=5,
        )
        request = RequestInfo(
            request_id="test-request",
            status="completed",
            scheduler_node_id=0,
            scheduler_process_id=0,
            scheduler_start_time=start_time,
        )

        action = constraint(state, request)
        assert isinstance(action, SchedulerUpdateAction)
        assert action.request_queuing == "continue"
        assert action.request_processing == "continue"

        state_exceeded = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=start_time,
            created_requests=15,
            processed_requests=15,
        )
        action_exceeded = constraint(state_exceeded, request)
        assert action_exceeded.request_queuing == "stop"
        assert action_exceeded.request_processing == "stop_local"


class TestConstraintNoneRequest:
    """State-only constraint evaluation with request=None."""

    @pytest.mark.smoke
    def test_max_duration_accepts_none_request(self):
        """max_duration can fire from scheduler state without a request.

        ## WRITTEN BY AI ##
        """
        constraint = MaxDurationConstraint(args=MaxDurationConstraintArgs(seconds=1.0))
        start_time = time.time() - 5.0
        state = SchedulerState(
            node_id=0, num_processes=1, start_scheduling_time=start_time
        )
        action = constraint(state, None)
        assert action.request_queuing == "stop"
        assert action.request_processing == "stop_local"

    @pytest.mark.smoke
    def test_max_requests_accepts_none_request(self):
        """max_requests evaluates counts with request=None.

        ## WRITTEN BY AI ##
        """
        constraint = MaxNumberConstraint(args=MaxRequestsConstraintArgs(count=10))
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=time.time(),
            created_requests=3,
            processed_requests=3,
        )
        action = constraint(state, None)
        assert action.request_queuing == "continue"
        assert action.request_processing == "continue"

    @pytest.mark.smoke
    def test_min_requests_accepts_none_request(self):
        """min_requests evaluates counts with request=None.

        ## WRITTEN BY AI ##
        """
        constraint = MinNumberConstraint(args=MinRequestsConstraintArgs(count=10))
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=time.time(),
            created_requests=3,
            processed_requests=3,
        )
        action = constraint(state, None)
        assert action.request_queuing == "continue"
        assert action.request_processing == "continue"

    @pytest.mark.smoke
    def test_max_errors_accepts_none_request(self):
        """max_errors evaluates error counts with request=None.

        ## WRITTEN BY AI ##
        """
        constraint = MaxErrorsConstraint(args=MaxErrorsConstraintArgs(count=5))
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=time.time(),
            errored_requests=5,
        )
        action = constraint(state, None)
        assert action.request_queuing == "stop"
        assert action.request_processing == "stop_all"

    @pytest.mark.smoke
    def test_max_error_rate_none_request_does_not_record_sample(self):
        """Poll rechecks must not append to the sliding error window.

        ## WRITTEN BY AI ##
        """
        constraint = MaxErrorRateConstraint(
            args=MaxErrorRateConstraintArgs(rate=0.5, window=5)
        )
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=time.time(),
            processed_requests=0,
        )
        constraint(state, None)
        assert constraint.error_window == []

    @pytest.mark.smoke
    def test_max_global_error_rate_accepts_none_request(self):
        """Global error rate evaluates from state with request=None.

        ## WRITTEN BY AI ##
        """
        constraint = MaxGlobalErrorRateConstraint(
            args=MaxGlobalErrorRateConstraintArgs(rate=0.5, minimum=1)
        )
        state = SchedulerState(
            node_id=0,
            num_processes=1,
            start_scheduling_time=time.time(),
            processed_requests=10,
            errored_requests=1,
        )
        action = constraint(state, None)
        assert action.request_queuing == "continue"
        assert action.request_processing == "continue"
