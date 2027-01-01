"""Discover speculative metrics from successful, already-windowed requests."""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial

from guidellm.benchmark.metrics.metric_definitions import MetricDefinition
from guidellm.schemas import (
    DistributionSummary,
    GenerativeRequestStats,
    VLLMSpeculativeDecodingMetrics,
)
from guidellm.schemas.base.metrics import (
    DistributionMetric,
    FloatMetric,
    MetricFilter,
)
from guidellm.utils.metrics import metric_key

__all__ = ["speculative_metric_definitions"]


@dataclass(frozen=True, slots=True)
class _AcceptanceCounts:
    """Private matched-counter inputs, retained only while compiling a benchmark."""

    steps: int | None
    accepted: int | None
    drafted: int | None
    tails: tuple[int, ...] | None
    step_lengths: dict[float, int] | None = None
    step_rates: dict[float, int] | None = None
    verified: int | None = None
    step_verification_lengths: dict[float, int] | None = None
    step_verified_rates: dict[float, int] | None = None


def speculative_metric_definitions(
    successful: Sequence[GenerativeRequestStats],
) -> Iterator[MetricDefinition]:
    """
    Discover overall, phase, and position variants using successful requests only.

    Requests overlapping the measurement window contribute their full counters;
    verification steps are not prorated. Interpret each request once and share
    histogram tails and matched pairs between processing callbacks. Read raw response
    metrics directly; the only report payloads constructed are the final entries.

    :param successful: Successful requests selected by the caller's measurement window
    :return: Per-entry computations, with no definitions for unsupported groups
    """
    groups: dict[str | None, list[_AcceptanceCounts]] = {
        None: [],
        "reasoning": [],
        "content": [],
    }
    for request in successful:
        for phase, counts in _request_counts(request):
            groups[phase].append(counts)

    for phase, counters in groups.items():
        if not counters:
            continue
        filters = (
            ()
            if phase is None
            else (MetricFilter(key="generation_phase", value=phase),)
        )
        yield from _ratio_definitions(
            "acceptance_length",
            "tokens/step",
            filters,
            counters,
            _length_counts,
        )
        yield from _ratio_definitions(
            "acceptance_rate", "%", filters, counters, _rate_counts
        )
        if any(item.verified is not None for item in counters):
            yield from _ratio_definitions(
                "verified_acceptance_rate",
                "%",
                filters,
                counters,
                _verified_rate_counts,
            )
            yield from _ratio_definitions(
                "verification_length",
                "tokens/step",
                filters,
                counters,
                _verification_length_counts,
            )
        yield from _step_definitions(counters, filters)

        # Calculate draft position-specific acceptance ratios
        max_position = max(len(item.tails or ()) for item in counters)
        for position in range(1, max_position + 1):
            position_filters = (
                *filters,
                MetricFilter(key="draft_position", value=str(position)),
            )
            yield from _ratio_definitions(
                "cumulative_acceptance",
                "ratio",
                position_filters,
                counters,
                partial(_position_counts, position=position, conditional=False),
            )
            yield from _ratio_definitions(
                "conditional_acceptance",
                "ratio",
                position_filters,
                counters,
                partial(_position_counts, position=position, conditional=True),
            )


def _request_counts(
    request: GenerativeRequestStats,
) -> Iterator[tuple[str | None, _AcceptanceCounts]]:
    """Interpret schema-validated counters"""
    raw = (
        request.response_metrics.speculative_decoding
        if request.response_metrics is not None
        else None
    )
    if raw is None:
        return
    arrays = (raw.per_step_accepted, raw.per_step_drafted, raw.per_step_verified)
    if len({len(values) for values in arrays if values is not None}) > 1:
        warnings.warn(
            "Ignoring speculative per-step counters with mismatched lengths.",
            stacklevel=2,
        )
        # Keep independent summaries and leave the captured response intact for replay.
        raw = raw.model_copy(
            update={
                "per_step_accepted": None,
                "per_step_drafted": None,
                "per_step_verified": None,
            }
        )
    steps = raw.num_spec_steps
    accepted = raw.num_accepted_draft_tokens
    drafted = raw.num_draft_tokens
    verified = raw.num_verified_draft_tokens
    histogram = raw.acceptance_histogram
    detailed = _detailed_counts(
        raw, request.output_metrics.reasoning_tokens, request.output_metrics.text_tokens
    )
    if (
        steps is None
        and accepted is None
        and drafted is None
        and verified is None
        and histogram is None
        and raw.per_step_verified is None
        and detailed is None
    ):
        return
    step_lengths = detailed[0].step_lengths if detailed is not None else None
    if histogram is not None:
        step_lengths = {j + 1: count for j, count in enumerate(histogram) if count}
    yield (
        None,
        _AcceptanceCounts(
            steps,
            accepted,
            drafted,
            _histogram_tails(histogram),
            step_lengths,
            detailed[0].step_rates if detailed is not None else None,
            verified,
            (
                detailed[0].step_verification_lengths
                if detailed is not None
                else dict(Counter[float](raw.per_step_verified))
                if raw.per_step_verified is not None
                else None
            ),
            detailed[0].step_verified_rates if detailed is not None else None,
        ),
    )
    if detailed is not None:
        for phase, counts in zip(("reasoning", "content"), detailed[1:], strict=True):
            if counts is not None:
                yield phase, counts


def _histogram_tails(histogram: list[int] | None) -> tuple[int, ...] | None:
    if histogram is None:
        return None
    tails = [0] * (len(histogram) - 1)
    tail = 0
    for j in range(len(histogram) - 1, 0, -1):
        tail += histogram[j]
        tails[j - 1] = tail
    return tuple(tails)


def _detailed_counts(
    raw: VLLMSpeculativeDecodingMetrics,
    reasoning_tokens: int | None,
    output_tokens: int | None,
) -> (
    tuple[_AcceptanceCounts, _AcceptanceCounts | None, _AcceptanceCounts | None] | None
):
    """Summarize detailed counters with optional whole-step phase attribution."""
    accepted = raw.per_step_accepted
    drafted = raw.per_step_drafted
    verified = raw.per_step_verified
    if accepted is None:
        return None

    phase_available = reasoning_tokens is not None and output_tokens is not None
    # Interpret details in one scan, retaining width even for empty phases.
    histograms: list[Counter[int]] = [Counter(), Counter()]
    rates: list[Counter[float]] = [Counter(), Counter()]
    verified_rates: list[Counter[float]] = [Counter(), Counter()]
    verification_lengths: list[Counter[float]] = [Counter(), Counter()]
    steps = [0, 0]
    accepted_totals = [0, 0]
    drafted_totals = [0, 0]
    verified_totals = [0, 0]
    position = 1  # Zero-based offset after the initial non-speculative token.
    max_position = raw.num_spec_tokens or 0
    for index, num_accepted in enumerate(accepted):
        phase = (
            0
            if phase_available
            and reasoning_tokens is not None
            and position < reasoning_tokens
            else 1
        )
        steps[phase] += 1
        accepted_totals[phase] += num_accepted
        histograms[phase][num_accepted] += 1
        max_position = max(max_position, num_accepted)
        if drafted is not None:
            num_drafted = drafted[index]
            drafted_totals[phase] += num_drafted
            if num_drafted > 0:
                rates[phase][100 * num_accepted / num_drafted] += 1
            max_position = max(max_position, num_drafted)
        if verified is not None:
            num_verified = verified[index]
            verified_totals[phase] += num_verified
            verification_lengths[phase][num_verified] += 1
            if num_verified > 0:
                verified_rates[phase][100 * num_accepted / num_verified] += 1
        position += num_accepted + 1

    if raw.acceptance_histogram is not None:
        max_position = max(max_position, len(raw.acceptance_histogram) - 1)

    overall = _AcceptanceCounts(
        len(accepted),
        sum(accepted_totals),
        sum(drafted_totals) if drafted is not None else None,
        None,
        {j + 1: count for j, count in (histograms[0] + histograms[1]).items()},
        dict(rates[0] + rates[1]) if drafted is not None else None,
        sum(verified_totals) if verified is not None else None,
        dict(verification_lengths[0] + verification_lengths[1])
        if verified is not None
        else None,
        dict(verified_rates[0] + verified_rates[1]) if verified is not None else None,
    )
    if not phase_available:
        return overall, None, None

    # Server acceptance precedes terminal trimming, so output_tokens must not
    # truncate counters or shift the reconstructed step-start offsets.
    phases = [
        _AcceptanceCounts(
            steps[phase],
            accepted_totals[phase],
            drafted_totals[phase] if drafted is not None else None,
            _histogram_tails(
                [histograms[phase].get(j, 0) for j in range(max_position + 1)]
            ),
            {j + 1: count for j, count in histograms[phase].items()},
            dict(rates[phase]) if drafted is not None else None,
            verified_totals[phase] if verified is not None else None,
            dict(verification_lengths[phase]) if verified is not None else None,
            dict(verified_rates[phase]) if verified is not None else None,
        )
        for phase in (0, 1)
    ]
    return overall, phases[0], phases[1]


def _step_definitions(
    counters: list[_AcceptanceCounts], filters: tuple[MetricFilter, ...]
) -> Iterator[MetricDefinition]:
    for family, units, histograms in (
        ("acceptance_length", "tokens/step", [item.step_lengths for item in counters]),
        ("acceptance_rate", "%", [item.step_rates for item in counters]),
        (
            "verification_length",
            "tokens/step",
            [item.step_verification_lengths for item in counters],
        ),
        (
            "verified_acceptance_rate",
            "%",
            [item.step_verified_rates for item in counters],
        ),
    ):
        available = [histogram for histogram in histograms if histogram is not None]
        if not available:
            continue
        name = f"speculative_decoding.per_step_{family}"
        yield MetricDefinition(
            metric_key(name, filters),
            partial(
                _step_distribution, available, name=name, units=units, filters=filters
            ),
        )


def _step_distribution(
    histograms: list[dict[float, int]],
    *,
    name: str,
    units: str,
    filters: tuple[MetricFilter, ...],
) -> DistributionMetric:
    # Keep histogram frequencies compressed, including for summary-only responses.
    frequencies: Counter[float] = Counter()
    for histogram in histograms:
        frequencies.update(histogram)
    return DistributionMetric.from_summary(
        DistributionSummary.from_values(
            list(frequencies.items()), count=sum(frequencies.values())
        ),
        name=name,
        units=units,
        filters=filters,
    )


def _length_counts(item: _AcceptanceCounts) -> tuple[int, int] | None:
    if item.steps is None or item.accepted is None:
        return None
    return item.steps + item.accepted, item.steps


def _rate_counts(item: _AcceptanceCounts) -> tuple[int, int] | None:
    if item.accepted is None or item.drafted is None:
        return None
    return 100 * item.accepted, item.drafted


def _verified_rate_counts(item: _AcceptanceCounts) -> tuple[int, int] | None:
    if item.accepted is None or item.verified is None:
        return None
    return 100 * item.accepted, item.verified


def _verification_length_counts(item: _AcceptanceCounts) -> tuple[int, int] | None:
    if item.verified is None or item.steps is None:
        return None
    return item.verified, item.steps


def _position_counts(
    item: _AcceptanceCounts, *, position: int, conditional: bool
) -> tuple[int, int] | None:
    if item.tails is None:
        return None
    tails = item.tails
    tail = tails[position - 1] if position <= len(tails) else 0
    previous = tails[position - 2] if 1 < position <= len(tails) + 1 else 0
    denominator = previous if conditional and position > 1 else item.steps or 0
    return tail, denominator


def _ratio_definitions(
    family: str,
    units: str,
    filters: tuple[MetricFilter, ...],
    counters: list[_AcceptanceCounts],
    counts: Callable[[_AcceptanceCounts], tuple[int, int] | None],
) -> Iterator[MetricDefinition]:
    pairs = [
        pair for item in counters if (pair := counts(item)) is not None and pair[1] > 0
    ]
    name = f"speculative_decoding.{family}"
    pooled_name = f"speculative_decoding.pooled_{family}"
    yield MetricDefinition(
        metric_key(name, filters),
        partial(_distribution, pairs, name=name, units=units, filters=filters),
    )
    yield MetricDefinition(
        metric_key(pooled_name, filters),
        partial(_pooled, pairs, name=pooled_name, units=units, filters=filters),
    )


def _distribution(
    pairs: list[tuple[int, int]],
    *,
    name: str,
    units: str,
    filters: tuple[MetricFilter, ...],
) -> DistributionMetric:
    return DistributionMetric.from_summary(
        DistributionSummary.from_values([a / b for a, b in pairs]),
        name=name,
        units=units,
        filters=filters,
    )


def _pooled(
    pairs: list[tuple[int, int]],
    *,
    name: str,
    units: str,
    filters: tuple[MetricFilter, ...],
) -> FloatMetric | None:
    denominator = sum(b for _, b in pairs)
    if not denominator:
        return None
    return FloatMetric(
        name=name,
        units=units,
        filters=list(filters),
        value=sum(a for a, _ in pairs) / denominator,
    )
