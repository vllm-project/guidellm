"""
Primary interface for executing and re-importing generative text benchmarks.

This module orchestrates comprehensive benchmarking workflows by coordinating backend
initialization, data loading, profile configuration, and output generation. It provides
two main entry points: `benchmark_generative_text` for executing new benchmarks and
`reimport_benchmarks_report` for re-exporting existing results. The resolution functions
convert user-provided arguments into fully configured components, handling backend
validation, data preprocessing, profile constraints, and output format specifications.
"""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, TypeAlias, TypeVar

from guidellm.backends import Backend
from guidellm.benchmark.benchmarker import (
    DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
    Benchmarker,
    ensure_not_in_live_response_callback,
    validate_live_response_options,
)
from guidellm.benchmark.outputs import (
    GenerativeBenchmarkerConsole,
    GenerativeBenchmarkerOutput,
)
from guidellm.benchmark.profiles import Profile, ProfileFactory
from guidellm.benchmark.progress import (
    BenchmarkerProgress,
    CompositeBenchmarkerProgress,
    GenerativeConsoleBenchmarkerProgress,
    GenerativeLoggingBenchmarkerProgress,
)
from guidellm.benchmark.schemas import (
    GenerativeBenchmark,
    GenerativeBenchmarkAccumulator,
    GenerativeBenchmarksReport,
    GenerativeLiveResponse,
)
from guidellm.collectors import CollectorProcess
from guidellm.data import (
    DataLoader,
    create_data_loader,
)
from guidellm.logger import logger
from guidellm.scheduler import (
    ConstraintInitializer,
    ConstraintsInitializerFactory,
    NonDistributedEnvironment,
)
from guidellm.schemas import (
    GenerationRequest,
    GenerationResponse,
)
from guidellm.schemas.backends import BackendArgs
from guidellm.schemas.benchmark import (
    BenchmarkArgs,
    BenchmarkOutputArgs,
    BenchmarkScenario,
    CollectorArgs,
    GenerativeMetricsArgs,
    OutputFileError,
    ProfileArgs,
)
from guidellm.utils.console import Console
from guidellm.utils.mixins import InfoMixin
from guidellm.utils.registry import RegistryMixin

__all__ = [
    "LiveResponseCallback",
    "benchmark_generative_text",
    "reimport_benchmarks_report",
]

LiveResponseCallback: TypeAlias = Callable[[GenerativeLiveResponse], Awaitable[Any]]
"""Asynchronous callback invoked with each live benchmark response."""


# Helper Functions


async def resolve_backend(
    backend_args: BackendArgs,
    console: Console | None = None,
) -> tuple[Backend, str]:
    """
    Initialize and validate a backend instance for benchmarking execution.

    Handles backend creation from type identifiers or pre-configured instances,
    performs startup validation, and resolves the default model if not specified.
    The backend is shut down after validation to ensure clean state for subsequent
    benchmark execution.

    All backend-specific options (target, model, request_format, etc.) are passed
    through ``backend_kwargs``. Options with a ``None`` value are filtered out so
    that backends which do not accept a given parameter are not sent unexpected
    keyword arguments.

    :param backend: Backend type identifier or pre-configured Backend instance
    :param console: Console instance for progress reporting, or None
    :param backend_kwargs: Keyword arguments passed to backend initialization
        (e.g. target, model, request_format)
    :return: Tuple of initialized Backend instance and resolved model identifier
    """
    console_step = (
        console.print_update_step(title=f"Initializing backend {backend_args.kind}")
        if console
        else None
    )

    backend_instance = Backend.create(backend_args)

    if console_step:
        console_step.update(
            f"{backend_instance.__class__.__name__} backend initialized"
        )

    if backend_instance.backend_defines_model:
        # GuideLLM already knows the model from configuration, so there is no need
        # to start the backend in the main process just to query it. Workers always
        # start and validate the engine before making requests.
        if console_step:
            console_step.update(
                title="Resolving default model from backend.default_model",
                status_level="info",
            )
        model = await backend_instance.default_model()
    else:
        await backend_instance.process_startup()
        try:
            await backend_instance.validate()

            if console_step:
                console_step.update(
                    title="Resolving default model from backend.default_model",
                    status_level="info",
                )
            model = await backend_instance.default_model()
        finally:
            await backend_instance.process_shutdown()

    if console_step:
        console_step.finish(
            title=(
                f"{backend_instance.__class__.__name__} backend validated "
                f"with model {model}"
            ),
            details=backend_instance.info,
            status_level="success",
        )

    return backend_instance, model


async def resolve_tokenizer(
    args: BenchmarkArgs,
    model: str | None,
    console: Console | None = None,
) -> None:
    """
    Resolve the tokenization processor, defaulting to model if not provided.

    :param args: BenchmarkArgs containing tokenizer configuration
    :param model: Resolved model identifier from the backend, used as default if
        tokenizer model is not specified
    :param console: Console instance for progress reporting, or None
    :return: None (the tokenizer model is set in-place on args.tokenizer)
    """
    console_step = (
        console.print_update_step(title=f"Resolving tokenizer {args.tokenizer}")
        if console
        else None
    )

    if args.tokenizer.model is not None:
        model = args.tokenizer.model
        if console_step:
            console_step.finish(
                title=f"Tokenizer resolved, Using tokenizer '{model}' from arguments",
                details=args.tokenizer.model_dump(mode="json"),
                status_level="success",
            )
    else:
        args.tokenizer.model = model
        if console_step:
            console_step.finish(
                title=f"Tokenizer resolved, using model '{model}' as tokenizer",
                details=args.tokenizer.model_dump(mode="json"),
                status_level="success",
            )


BaseTypeT = TypeVar("BaseTypeT")


def resolve_item_from_registry(
    base_type: type[BaseTypeT],
    registry: type[RegistryMixin],
    item: Any,
    extras: dict[str, Any] | None = None,
) -> BaseTypeT:
    """
    Resolve an item from a registry, instantiating it if necessary.

    :param base_type: The expected base type of the item
    :param item: The item to resolve, either an instance or a string identifier
    :param registry: The registry to use for resolving string identifiers
    :param extras: Additional keyword arguments to pass during instantiation
    :return: The resolved item as an instance of the base type
    :raises ValueError: If the item cannot be resolved from the registry
    :raises TypeError: If the resolved item is not of the expected base type
    """
    if isinstance(item, base_type):
        return item
    else:
        kwargs: dict[str, Any] = extras.copy() if extras is not None else {}
        if isinstance(item, str):
            item_type = item
        else:
            item_dict = dict(item)
            item_type = item_dict.pop("type", None)
            if item_type is None:
                raise ValueError(
                    f"Item dictionary must contain a 'type' key to resolve from "
                    f"{registry.__class__.__name__}."
                )
            kwargs.update(item_dict)

        if (item_class := registry.get_registered_object(item_type)) is None:
            raise ValueError(
                f"Item type '{item_type}' is not registered in the "
                f"{registry.__class__.__name__}."
            )
        if not issubclass(item_class, base_type):
            raise TypeError(
                f"Resolved item type '{item_type}' is not a subclass of "
                f"{base_type.__name__}."
            )
        return item_class(**kwargs)


def resolve_constraints(
    args: BenchmarkArgs,
    **extra_constraints: ConstraintInitializer | Any,
) -> dict[str, Any]:
    """
    Resolve all constraint sources into a unified constraints dictionary.

    Resolves the explicit ``constraints`` list from args into a single dict keyed
    by constraint registry names. Also merges any programmatically provided extra
    constraints.

    :param args: Benchmark configuration containing constraint fields
    :param extra_constraints: Additional constraint initializers passed programmatically
    :return: Dictionary mapping constraint keys to initializers or raw values
    """
    resolved: dict[str, Any] = {}

    for constraint_arg in args.constraints:
        resolved[constraint_arg.constraint_key] = ConstraintsInitializerFactory.create(
            constraint_arg
        )

    for key, val in extra_constraints.items():
        if isinstance(val, dict) and "type_" in val:
            resolved[key] = ConstraintsInitializerFactory.deserialize(
                initializer_dict=val
            )
        else:
            resolved[key] = val

    return resolved


async def resolve_profile(
    profile: ProfileArgs | Profile,
    constraints: dict[str, Any] | None,
    console: Console | None = None,
    random_seed: int = 42,
    **profile_kwargs: Any,
) -> Profile:
    """
    Resolve and configure a benchmark profile with rate and constraint settings.

    Constructs a Profile instance from type identifiers or validates pre-configured
    profiles.

    :param profile: Profile type identifier or pre-configured Profile instance
    :param constraints: Pre-resolved constraints dictionary for benchmark limits
    :param console: Console instance for progress reporting, or None
    :param random_seed: Seed for reproducible random operations in profile strategies
    :param profile_kwargs: Additional profile-specific arguments such as data and
        data_samples, used by some profiles and ignored by others.
    :return: Configured Profile instance ready for benchmarking
    :raises ValueError: If constraints are provided with a pre-configured Profile
    """
    console_step = (
        console.print_update_step(title=f"Resolving profile {profile}")
        if console
        else None
    )

    if not isinstance(profile, Profile):
        profile = ProfileFactory.create(
            profile, random_seed, constraints, **profile_kwargs
        )
    elif constraints:
        raise ValueError(
            "Constraints must be empty when providing a Profile instance. "
            f"Provided constraints: {constraints} ; provided profile: {profile}"
        )

    if console_step:
        console_step.finish(
            title=f"{profile.__class__.__name__} profile resolved",
            details=InfoMixin.extract_from_obj(profile),
            status_level="success",
        )

    return profile


async def resolve_collectors(
    collectors: list[CollectorArgs],
    console: Console | None = None,
) -> CollectorProcess | None:
    """
    Start a collector process for the configured collectors.

    :param collectors: Arguments for each collector, in configuration order
    :param console: Console instance for progress reporting, or None
    :return: The started collector process, or None without any collectors
    :raises RuntimeError: If a collector cannot be created
    """
    if not collectors:
        return None

    console_step = (
        console.print_update_step(title="Starting collectors") if console else None
    )

    process = CollectorProcess(collectors)
    await process.start()

    if console_step:
        console_step.finish(
            title="Collectors started",
            details=[collector.model_dump(mode="json") for collector in collectors],
            status_level="success",
        )

    return process


async def resolve_output_formats(
    outputs: list[BenchmarkOutputArgs],
    console: Console | None = None,
) -> list[GenerativeBenchmarkerOutput]:
    """
    Resolve output format specifications into configured output handler instances.

    :param outputs: List of BenchmarkOutputArgs specifying output kind and path
    :param console: Console instance for progress reporting, or None
    :return: Ordered list of configured output handler instances, one per input
        specification (repeated kinds are preserved as separate entries)
    """
    console_step = (
        console.print_update_step(title="Resolving output formats") if console else None
    )

    resolved: list[GenerativeBenchmarkerOutput] = []
    for output_arg in outputs:
        resolved.append(GenerativeBenchmarkerOutput.resolve(output_arg))

    if console_step:
        console_step.finish(
            title="Output formats resolved",
            details=[args.model_dump(mode="json") for args in outputs],
            status_level="success",
        )

    return resolved


_SKIP_FIELDS: frozenset[str] = frozenset({"profile", "constraints"})
_PROFILE_RATE_FIELDS: frozenset[str] = frozenset({"rate", "streams", "users"})
_CONSTRAINT_LIST_FIELDS: frozenset[str] = frozenset(
    {
        "seconds",
        "count",
        "rate",
    }
)


async def _finalize_outputs(
    report: GenerativeBenchmarksReport,
    pairs: Iterable[tuple[BenchmarkOutputArgs, GenerativeBenchmarkerOutput]],
) -> tuple[list[tuple[str, Any]], list[tuple[str, Exception]]]:
    """
    Finalize every output, keeping the rest when one of them fails.

    The benchmarks have already run by this point, so one unwritable path must not
    discard the results the other outputs would have saved.

    :param report: The report to hand to each output
    :param pairs: Output arguments paired with the resolved output handler
    :return: Successful ``(kind, result)`` pairs, and the ``(kind, error)`` failures
    """
    results: list[tuple[str, Any]] = []
    errors: list[tuple[str, Exception]] = []
    for args, output in pairs:
        try:
            results.append((args.kind, await output.finalize(report)))
        except Exception as err:  # noqa: BLE001 - reported per output below
            logger.error("Output '{}' failed to finalize: {}", args.kind, err)
            errors.append((args.kind, err))
    return results, errors


def _assert_fields_equal(
    objects: list[Any],
    field_names: Iterable[str],
    skip: frozenset[str],
    context: str,
) -> None:
    """
    Raise :class:`NotImplementedError` if any field in *field_names* differs
    across *objects* (skipping names in *skip*).

    :param objects: Homogeneous list of Pydantic model instances to compare
    :param field_names: Field names to check
    :param skip: Field names to exclude from comparison
    :param context: Label used in the error message (e.g. ``"benchmark"``)
    """
    base = objects[0]
    for field_name in field_names:
        if field_name in skip:
            continue
        base_val = base.__dict__[field_name]
        for other in objects[1:]:
            if other.__dict__[field_name] != base_val:
                raise NotImplementedError(
                    f"Differing {context} field '{field_name}' cannot be merged. "
                    "All sub-benchmarks must share the same value for this field."
                )


def resolve_to_single_benchmark(benchmarks: list[BenchmarkArgs]) -> BenchmarkArgs:
    """
    Collapse multiple benchmark argument sets into a single instance.

    NOTE: This is a temporary workaround to support the new config format with the
    existing initization flow. This method will be removed once we support arbitrarily
    overriding any fields in spec (or at least handle supported overrides better).

    Temporary adapter that bridges the new multi-benchmark configuration format
    to the old single-benchmark internal pipeline.  All fields must be equal
    across the provided benchmarks except for recognised list-capable fields
    (see ``_PROFILE_RATE_FIELDS`` and ``_CONSTRAINT_LIST_FIELDS``), which are
    flattened into a single list.

    :param benchmarks: One or more benchmark argument instances to merge
    :return: A single, merged ``BenchmarkArgs`` ready for execution
    :raises NotImplementedError: If any non-mergeable field differs across benchmarks
    """
    # Use this for determining correct field kinds
    # `kind` should not chnage between benchmarks
    base = benchmarks[0]

    _assert_fields_equal(
        benchmarks, BenchmarkArgs.model_fields, _SKIP_FIELDS, "benchmark"
    )

    # BEGIN: profile hack
    profiles = [b.profile for b in benchmarks]
    profile_cls = type(base.profile)
    _assert_fields_equal(
        profiles, profile_cls.model_fields, _PROFILE_RATE_FIELDS, "profile"
    )

    # Get the correct "rate" field for the profile
    rate_field = next(
        (f for f in _PROFILE_RATE_FIELDS if f in profile_cls.model_fields),
        None,
    )
    merged_profile = base.profile
    if rate_field is not None:
        merged_rates: list[Any] = []
        for bench in benchmarks:
            val = bench.profile.__dict__[rate_field]
            if isinstance(val, list | tuple):
                if len(val) > 1:
                    warnings.warn(
                        (
                            "One or more sub-benchmarks specified a list of"
                            " profile.{0}. This pattern is deprecated and will be"
                            " removed in a future release. Please use `--override"
                            " profile.{0} {1}` on the CLI or sub-benchmarks in the"
                            " config file instead."
                        ).format(rate_field, ",".join(str(v) for v in val)),
                        category=FutureWarning,
                        stacklevel=2,
                    )
                merged_rates.extend(val)
            else:
                merged_rates.append(val)

        profile_dump = base.profile.model_dump()
        profile_dump[rate_field] = merged_rates
        merged_profile = profile_cls.model_validate(profile_dump)
    # END: profile hack

    # BEGIN: constraints hack
    merged_constraints: list[Any] = []
    for idx in range(len(base.constraints)):
        constraints_at_idx = [b.constraints[idx] for b in benchmarks]
        constraint_cls = type(constraints_at_idx[0])
        _assert_fields_equal(
            constraints_at_idx,
            constraint_cls.model_fields,
            _CONSTRAINT_LIST_FIELDS,
            "constraint",
        )

        list_field = next(
            (f for f in _CONSTRAINT_LIST_FIELDS if f in constraint_cls.model_fields),
            None,
        )
        if list_field is None:
            merged_constraints.append(constraints_at_idx[0])
            continue

        merged_values: list[Any] = []
        for constraint in constraints_at_idx:
            val = constraint.__dict__[list_field]
            if isinstance(val, list | tuple):
                if len(val) > 1:
                    warnings.warn(
                        (
                            "One or more sub-benchmarks specified a list of"
                            " constraints[{0}].{1}. This pattern is deprecated and will"
                            " be removed in a future release. Please use `--override"
                            " constraints[{0}].{1} {2}` on the CLI or sub-benchmarks in"
                            " the config file instead."
                        ).format(idx, list_field, ",".join(str(v) for v in val)),
                        category=FutureWarning,
                        stacklevel=2,
                    )
                merged_values.extend(val)
            else:
                merged_values.append(val)

        constraint_dump = constraints_at_idx[0].model_dump()
        constraint_dump[list_field] = merged_values
        merged_constraints.append(constraint_cls.model_validate(constraint_dump))
    # END: constraints hack

    return base.model_copy(
        update={"profile": merged_profile, "constraints": merged_constraints}
    )


# Main Entrypoints Functions


async def benchmark_generative_text(  # noqa: C901
    args: BenchmarkScenario,
    progress: bool = True,
    console: Console | None = None,
    on_response: LiveResponseCallback | None = None,
    on_response_queue_size: int = DEFAULT_LIVE_RESPONSE_QUEUE_SIZE,
    **constraints: str | ConstraintInitializer | Any,
) -> tuple[GenerativeBenchmarksReport, list[tuple[str, Any]]]:
    """
    Execute a comprehensive generative text benchmarking workflow.

    Orchestrates the full benchmarking pipeline by resolving all components from
    provided arguments, executing benchmark runs across configured profiles, and
    finalizing results in specified output formats. Components include backend
    initialization, data loading, profile configuration, and output generation.

    :param args: Scenario configuration for the benchmark execution
    :param progress: Progress tracker for benchmark execution, or None for no tracking
    :param console: Console instance for status reporting, or None for silent operation
    :param on_response: Optional asynchronous callback (``async def`` function or
        callable with ``async def __call__``) receiving an isolated deep-copied
        :class:`GenerativeLiveResponse` for each finished request (completed,
        errored, or started-then-cancelled) as it arrives during execution.

        - **Execution context**: Invoked sequentially in FIFO order on a
          dedicated task in the benchmark's asyncio event loop. Synchronous
          callables are rejected upfront with :class:`TypeError`; offload
          blocking synchronous or CPU-bound work inside the callback using
          ``asyncio.to_thread(...)`` so the event loop stays responsive.
          Start any follow-up benchmark from the calling code after this call returns.
        - **Payload isolation & sampling**: Live responses retain full request
          and response payloads even when ``metrics.sample_size`` restricts
          report retention, and mutating them cannot affect the compiled report.
          If a live payload cannot be copied, its request still contributes
          to the final report.
        - **Slow-consumer handling**: Pending responses are buffered in a
          bounded FIFO queue of capacity ``on_response_queue_size``. When full,
          newly arriving live responses are dropped (with a warning on first
          drop and a summary warning when the sub-benchmark finishes) rather
          than blocking scheduler draining or distorting benchmark timings. All
          buffered responses are drained before each sub-benchmark completes;
          dropped live events never affect the final report or metrics.
        - **Failure & cancellation semantics**: Exceptions and
          :class:`asyncio.CancelledError` raised by the callback itself are
          logged and isolated so subsequent responses and the final report still
          complete. Cancelling the benchmark task itself cancels the live
          dispatcher immediately without waiting to drain pending callbacks and
          propagates :class:`asyncio.CancelledError`.
    :param on_response_queue_size: Maximum number of pending live responses
        buffered when ``on_response`` cannot keep up with incoming completions
        (must be an integer >= 1, defaults to ``256``)
    :param constraints: Additional constraint initializers for benchmark limits
    :return: Tuple of GenerativeBenchmarksReport and list of output format
        results
    :raises TypeError: If ``on_response`` is provided and is not an async callable
    :raises ValueError: If ``on_response_queue_size`` is less than 1
    :raises RuntimeError: If called from a live-response callback
    """
    ensure_not_in_live_response_callback()
    validate_live_response_options(on_response, on_response_queue_size)

    trackers: list[
        BenchmarkerProgress[GenerativeBenchmarkAccumulator, GenerativeBenchmark]
    ] = [GenerativeLoggingBenchmarkerProgress()]
    if progress:
        trackers.append(GenerativeConsoleBenchmarkerProgress())

    benchmark_args = resolve_to_single_benchmark(args.get_benchmarks())

    metrics_args = benchmark_args.metrics
    if not isinstance(metrics_args, GenerativeMetricsArgs):
        raise TypeError(
            f"Expected GenerativeMetricsArgs for generative text benchmark, "
            f"got {type(metrics_args).__name__}"
        )

    backend, model = await resolve_backend(
        backend_args=benchmark_args.backend,
        console=console,
    )
    await resolve_tokenizer(args=benchmark_args, model=model, console=console)
    request_loader: DataLoader[GenerationRequest] = await create_data_loader(
        loader_config=benchmark_args.data_loader,
        data_config=benchmark_args.data,
        tokenizer_config=benchmark_args.tokenizer,
        column_mapper_config=benchmark_args.data_column_mapper,
        preprocessors_config=benchmark_args.data_preprocessors,
        finalizer_config=benchmark_args.data_finalizer,
        random_seed=benchmark_args.seed.value,  # type: ignore[attr-defined]
        console=console,
    )

    warmup = benchmark_args.profile.warmup
    cooldown = benchmark_args.profile.cooldown

    constraints = resolve_constraints(benchmark_args, **constraints)
    profile = await resolve_profile(
        profile=benchmark_args.profile,
        constraints=constraints,
        console=console,
        random_seed=benchmark_args.seed.value,  # type: ignore[attr-defined]
    )
    output_formats = await resolve_output_formats(
        outputs=benchmark_args.outputs, console=console
    )

    report = GenerativeBenchmarksReport(config=args)
    if console:
        console.print_update(
            title="Setup complete, starting benchmarks...", status="success"
        )
        console.print("\n\n")

    collectors = await resolve_collectors(
        collectors=benchmark_args.collectors, console=console
    )

    benchmarker: Benchmarker[
        GenerativeBenchmark, GenerationRequest, GenerationResponse
    ] = Benchmarker()
    try:
        async for benchmark in benchmarker.run(
            accumulator_class=GenerativeBenchmarkAccumulator,
            benchmark_class=GenerativeBenchmark,
            requests=request_loader,  # type: ignore[arg-type]
            backend=backend,
            profile=profile,
            environment=NonDistributedEnvironment(),
            progress=CompositeBenchmarkerProgress(trackers),
            sample_size=metrics_args.sample_size,
            warmup=warmup,
            cooldown=cooldown,
            prefer_response_metrics=metrics_args.prefer_response_metrics,
            slo=metrics_args.slo,
            confidence=metrics_args.confidence,
            warnings=metrics_args.warnings,
            collectors=collectors,
            on_response=on_response,
            on_response_queue_size=on_response_queue_size,
        ):
            # Completed benchmark
            if benchmark:
                report.benchmarks.append(benchmark)
    finally:
        if collectors:
            await collectors.shutdown()

    # Read after the final strategy so the conclusion reflects every benchmark,
    # including the last, whose config was captured before it ran.
    if (conclusion := profile.conclusion) is not None:
        report.conclusions.append(conclusion)

    output_format_results, output_errors = await _finalize_outputs(
        report, zip(benchmark_args.outputs, output_formats, strict=True)
    )

    if console:
        await GenerativeBenchmarkerConsole(console=console).finalize(report)
        console.print("\n\n")
        console.print_update(
            title=(
                "Benchmarking complete, generated "
                f"{len(report.benchmarks)} benchmark(s)"
            ),
            status="success",
        )
        for kind, value in output_format_results:
            console.print_update(title=f"  {kind:<8}: {value}", status="debug")
        for kind, error in output_errors:
            console.print_update(title=f"  {kind:<8}: {error}", status="error")

    if output_errors:
        kinds = ", ".join(kind for kind, _ in output_errors)
        raise OutputFileError(f"Failed to write output(s): {kinds}")

    return report, output_format_results


async def reimport_benchmarks_report(
    file: Path,
    outputs: tuple[BenchmarkOutputArgs, ...] | list[dict[str, Any]],
) -> tuple[GenerativeBenchmarksReport, list[tuple[str, Any]]]:
    """
    Load and re-export an existing benchmarks report in specified output formats.

    :param file: Path to the existing benchmark report file to load
    :param outputs: Output format kind strings to resolve and finalize
    :return: Tuple of loaded GenerativeBenchmarksReport and dictionary of output
        results
    """
    console = Console()

    with console.print_update_step(
        title=f"Loading benchmarks from {file}..."
    ) as console_step:
        report = GenerativeBenchmarksReport.load_file(file)
        console_step.finish(
            "Import of old benchmarks complete;"
            f" loaded {len(report.benchmarks)} benchmark(s)"
        )

    output_args: list[BenchmarkOutputArgs] = []
    for fmt in outputs:
        output_args.append(BenchmarkOutputArgs.model_validate(fmt))

    output_results, output_errors = await _finalize_outputs(
        report,
        ((args, GenerativeBenchmarkerOutput.resolve(args)) for args in output_args),
    )

    for kind, value in output_results:
        console.print_update(title=f"  {kind:<8}: {value}", status="debug")
    for kind, error in output_errors:
        console.print_update(title=f"  {kind:<8}: {error}", status="error")

    if output_errors:
        kinds = ", ".join(kind for kind, _ in output_errors)
        raise OutputFileError(f"Failed to write output(s): {kinds}")

    return report, output_results
