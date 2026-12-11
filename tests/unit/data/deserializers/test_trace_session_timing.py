from __future__ import annotations

import pytest

from guidellm.data.deserializers.trace_session_timing import (
    TraceSessionTiming,
    derive_requeue_delays,
    graph_max_timestamp,
    graph_min_timestamp,
    shift_graph_timestamps,
)
from guidellm.data.schemas.conversation_graph_data import (
    ConversationGraphData,
    ConversationParentRef,
    ConversationTurnData,
)
from guidellm.schemas import RequestSettings


def _graph_with_timestamps(
    timestamps: list[float | None],
) -> ConversationGraphData:
    turns = []
    for index, timestamp in enumerate(timestamps):
        columns: dict = {"text_column": [f"t{index}"]}
        if timestamp is not None:
            columns["relative_timestamp_column"] = [timestamp]
        turns.append(
            ConversationTurnData(
                node_id=f"n{index}",
                columns=columns,
            )
        )
    return ConversationGraphData(turns=turns)


def _graph_with_timestamps_and_durations(
    timestamps: list[float],
    durations: list[float],
) -> ConversationGraphData:
    turns = []
    for index, (timestamp, duration) in enumerate(
        zip(timestamps, durations, strict=True)
    ):
        turns.append(
            ConversationTurnData(
                node_id=f"n{index}",
                columns={
                    "text_column": [f"t{index}"],
                    "relative_timestamp_column": [timestamp],
                    "request_duration_column": [duration],
                },
            )
        )
    return ConversationGraphData(turns=turns)


def _graph_with_parent_chain(
    timestamps: list[float],
    durations: list[float],
) -> ConversationGraphData:
    turns: list[ConversationTurnData] = []
    for index, (timestamp, duration) in enumerate(
        zip(timestamps, durations, strict=True)
    ):
        parents: list[ConversationParentRef] = []
        if index > 0:
            parents.append(ConversationParentRef(parent_node_id=f"n{index - 1}"))
        turns.append(
            ConversationTurnData(
                node_id=f"n{index}",
                parents=parents,
                columns={
                    "text_column": [f"t{index}"],
                    "relative_timestamp_column": [timestamp],
                    "request_duration_column": [duration],
                },
            )
        )
    return ConversationGraphData(turns=turns)


def _graph_with_parallel_branches(
    parent_duration: float,
    branch_duration: float,
) -> ConversationGraphData:
    return ConversationGraphData(
        turns=[
            ConversationTurnData(
                node_id="root",
                columns={
                    "text_column": ["root"],
                    "relative_timestamp_column": [0.0],
                    "request_duration_column": [parent_duration],
                },
            ),
            ConversationTurnData(
                node_id="left",
                parents=[ConversationParentRef(parent_node_id="root")],
                columns={
                    "text_column": ["left"],
                    "relative_timestamp_column": [10.0],
                    "request_duration_column": [branch_duration],
                },
            ),
            ConversationTurnData(
                node_id="right",
                parents=[ConversationParentRef(parent_node_id="root")],
                columns={
                    "text_column": ["right"],
                    "relative_timestamp_column": [10.0],
                    "request_duration_column": [branch_duration + 3.0],
                },
            ),
        ]
    )


def _relative_timestamps(graph: ConversationGraphData) -> list[float | None]:
    result: list[float | None] = []
    for turn in graph.turns:
        values = turn.columns.get("relative_timestamp_column")
        result.append(values[0] if values else None)
    return result


class TestTraceSessionTimingIntraSession:
    @pytest.mark.smoke
    def test_compresses_large_serial_gaps_and_shifts_later_requests(self):
        """Gaps above max_wait shrink; later timestamps shift by the trim.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, 1450.0, 1455.0])
        TraceSessionTiming(max_wait=30.0).apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 10.0, 40.0, 45.0])

    @pytest.mark.smoke
    def test_keeps_small_gaps_unchanged(self):
        """Gaps at or below max_wait are not compressed.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 5.0, 20.0])
        TraceSessionTiming(max_wait=30.0).apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 5.0, 20.0])

    @pytest.mark.smoke
    def test_parallel_equal_timestamps_stay_simultaneous(self):
        """Equal timestamps remain equal after compression.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 100.0, 100.0, 105.0])
        TraceSessionTiming(max_wait=10.0).apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 10.0, 10.0, 15.0])

    @pytest.mark.smoke
    def test_max_wait_none_is_noop(self):
        """Faithful replay leaves timestamps unchanged when max_wait is unset.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, 1450.0])
        TraceSessionTiming().apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 10.0, 1450.0])

    @pytest.mark.sanity
    def test_skips_none_timestamps(self):
        """Turns without relative_timestamp are left alone.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, None, 100.0])
        TraceSessionTiming(max_wait=10.0).apply(graph)
        result = _relative_timestamps(graph)
        assert result[0] == pytest.approx(0.0)
        assert result[1] is None
        assert result[2] == pytest.approx(10.0)

    @pytest.mark.smoke
    def test_max_wait_does_not_cross_sessions(self):
        """Intra-session compression on one graph does not rewrite another.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0, 1450.0])
        second = _graph_with_timestamps([0.0, 200.0])
        timing = TraceSessionTiming(max_wait=30.0)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 30.0])


class TestTraceSessionTimingInterSession:
    @pytest.mark.smoke
    def test_clamps_positive_gap_between_sessions(self):
        """A large idle from one session's last request to the next start is clamped.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 40.0])
        second = _graph_with_timestamps([200.0, 205.0])
        timing = TraceSessionTiming(max_session_wait=20.0)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([60.0, 65.0])

    @pytest.mark.smoke
    def test_overlapping_sessions_stay_parallel(self):
        """Sessions that restart at time 0 are not forced sequential.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 40.0])
        second = _graph_with_timestamps([0.0, 10.0])
        timing = TraceSessionTiming(max_session_wait=5.0)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 10.0])

    @pytest.mark.smoke
    def test_applies_after_intra_session_compression(self):
        """Intra-session trim can widen the inter-session gap that is then clamped.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0, 1450.0])
        second = _graph_with_timestamps([1500.0, 1505.0])
        timing = TraceSessionTiming(max_wait=30.0, max_session_wait=20.0)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([60.0, 65.0])

    @pytest.mark.smoke
    def test_max_session_wait_none_is_noop(self):
        """Faithful replay leaves session offsets unchanged when unset.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 20.0])
        second = _graph_with_timestamps([200.0, 205.0])
        timing = TraceSessionTiming(max_wait=30.0)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 20.0])
        assert _relative_timestamps(second) == pytest.approx([200.0, 205.0])


class TestTraceSessionTimingMinConcurrentSessions:
    @pytest.mark.smoke
    def test_packs_sequential_sessions_to_target_overlap(self):
        """Sequential sessions are shifted earlier so N overlap in steady state.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([20.0, 30.0]),
            _graph_with_timestamps([40.0, 50.0]),
        ]
        timing = TraceSessionTiming(min_concurrent_sessions=2)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[2]) == pytest.approx([10.0, 20.0])

    @pytest.mark.smoke
    def test_does_not_delay_already_overlapping_sessions(self):
        """Sessions that already start together stay at time 0.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 40.0])
        second = _graph_with_timestamps([0.0, 10.0])
        third = _graph_with_timestamps([0.0, 20.0])
        timing = TraceSessionTiming(min_concurrent_sessions=2)
        timing.apply(first)
        timing.apply(second)
        timing.apply(third)
        assert _relative_timestamps(first) == pytest.approx([0.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(third) == pytest.approx([0.0, 20.0])

    @pytest.mark.smoke
    def test_preserves_intra_session_spacing(self):
        """Packing shifts a session as a unit.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([50.0, 55.0, 60.0])
        timing = TraceSessionTiming(min_concurrent_sessions=2)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(second) == pytest.approx([0.0, 5.0, 10.0])

    @pytest.mark.smoke
    def test_unset_is_noop(self):
        """Faithful replay leaves session starts unchanged when unset.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([20.0, 30.0])
        timing = TraceSessionTiming()
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(second) == pytest.approx([20.0, 30.0])

    @pytest.mark.smoke
    def test_does_not_collapse_zero_duration_sessions(self):
        """Single-turn sessions keep distinct arrivals instead of packing to t=0.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0]),
            _graph_with_timestamps([0.5]),
            _graph_with_timestamps([60.0]),
            _graph_with_timestamps([60.5]),
        ]
        timing = TraceSessionTiming(min_concurrent_sessions=4)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.5])
        assert _relative_timestamps(sessions[2]) == pytest.approx([60.0])
        assert _relative_timestamps(sessions[3]) == pytest.approx([60.5])

    @pytest.mark.smoke
    def test_holds_lane_until_recorded_completion(self):
        """A lane frees when the prior session completes, not when it starts.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps_and_durations([0.0, 10.0], [5.0, 5.0])
        second = _graph_with_timestamps_and_durations([100.0, 110.0], [5.0, 5.0])
        timing = TraceSessionTiming(min_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(second) == pytest.approx([15.0, 25.0])

    @pytest.mark.sanity
    def test_earlier_shift_clamped_at_zero(self):
        """Pulling a session earlier cannot push raw timestamps below zero.

        A child timestamp can precede its parent, so the occupancy start is the
        earliest effective start. The shift is clamped at the earliest raw
        timestamp to keep relative timestamps non-negative.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps_and_durations([0.0], [1.0])
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="root",
                    columns={
                        "text_column": ["root"],
                        "relative_timestamp_column": [5.0],
                        "request_duration_column": [1.0],
                    },
                ),
                ConversationTurnData(
                    node_id="child",
                    parents=[ConversationParentRef(parent_node_id="root")],
                    columns={
                        "text_column": ["child"],
                        "relative_timestamp_column": [2.0],
                        "request_duration_column": [1.0],
                    },
                ),
            ]
        )
        timing = TraceSessionTiming(min_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([3.0, 0.0])
        assert graph_min_timestamp(graph) == pytest.approx(0.0)


class TestTraceSessionTimingMaxConcurrentSessions:
    @pytest.mark.smoke
    def test_staggers_equal_sessions_starting_together(self):
        """Sessions that all start at 0 are delayed into waves of size N.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
        ]
        timing = TraceSessionTiming(max_concurrent_sessions=2)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[2]) == pytest.approx([10.0, 20.0])
        assert _relative_timestamps(sessions[3]) == pytest.approx([10.0, 20.0])

    @pytest.mark.smoke
    def test_does_not_delay_when_overlap_below_cap(self):
        """Sessions already within the cap keep their original starts.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 40.0])
        second = _graph_with_timestamps([0.0, 10.0])
        timing = TraceSessionTiming(max_concurrent_sessions=2)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 40.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 10.0])

    @pytest.mark.smoke
    def test_preserves_intra_session_spacing(self):
        """Delaying shifts a session as a unit.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([0.0, 5.0, 10.0])
        timing = TraceSessionTiming(max_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(second) == pytest.approx([10.0, 15.0, 20.0])

    @pytest.mark.smoke
    def test_unset_is_noop(self):
        """Faithful replay leaves session starts unchanged when unset.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([0.0, 10.0])
        timing = TraceSessionTiming()
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 10.0])

    @pytest.mark.smoke
    def test_does_not_collapse_zero_duration_sessions(self):
        """Single-turn sessions keep distinct arrivals instead of spreading apart.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0]),
            _graph_with_timestamps([0.5]),
            _graph_with_timestamps([0.0]),
            _graph_with_timestamps([0.5]),
        ]
        timing = TraceSessionTiming(max_concurrent_sessions=2)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.5])
        assert _relative_timestamps(sessions[2]) == pytest.approx([0.0])
        assert _relative_timestamps(sessions[3]) == pytest.approx([0.5])

    @pytest.mark.regression
    def test_instantaneous_session_does_not_release_occupied_lane(self):
        """Keep an occupied lane reserved across an instantaneous arrival.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps_and_durations([0.0], [10.0])
        instantaneous = _graph_with_timestamps([1.0])
        last = _graph_with_timestamps_and_durations([2.0], [2.0])
        timing = TraceSessionTiming(max_concurrent_sessions=1)
        for session in (first, instantaneous, last):
            timing.apply(session)

        assert _relative_timestamps(first) == [0.0]
        assert _relative_timestamps(instantaneous) == [1.0]
        assert _relative_timestamps(last) == [10.0]

    @pytest.mark.smoke
    def test_staggers_single_turn_sessions_by_recorded_duration(self):
        """Equal start times with duration occupy lanes until api_time elapses.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps_and_durations([0.0], [10.0]),
            _graph_with_timestamps_and_durations([0.0], [10.0]),
            _graph_with_timestamps_and_durations([0.0], [10.0]),
            _graph_with_timestamps_and_durations([0.0], [10.0]),
        ]
        timing = TraceSessionTiming(max_concurrent_sessions=2)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.0])
        assert _relative_timestamps(sessions[2]) == pytest.approx([10.0])
        assert _relative_timestamps(sessions[3]) == pytest.approx([10.0])

    @pytest.mark.smoke
    def test_holds_lane_for_serial_chain_with_equal_timestamps(self):
        """A chain at one timestamp holds the lane for the sum of durations.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_parent_chain([0.0, 0.0], [5.0, 3.0])
        second = _graph_with_timestamps_and_durations([0.0], [1.0])
        timing = TraceSessionTiming(max_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(second) == pytest.approx([8.0])

    @pytest.mark.smoke
    def test_holds_lane_for_longest_parallel_branch(self):
        """Parallel branches extend occupancy to the longest completion time.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_parallel_branches(parent_duration=2.0, branch_duration=5.0)
        second = _graph_with_timestamps_and_durations([0.0], [1.0])
        timing = TraceSessionTiming(max_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(second)
        # root ends at 2; the longer branch ends at 10 + 8
        assert _relative_timestamps(second) == pytest.approx([18.0])

    @pytest.mark.sanity
    def test_holds_lane_for_reversed_parent_chain(self):
        """The fixpoint converges when children are listed before parents.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_parent_chain([0.0, 0.0], [5.0, 3.0])
        first.turns.reverse()
        second = _graph_with_timestamps_and_durations([0.0], [1.0])
        timing = TraceSessionTiming(max_concurrent_sessions=1)
        timing.apply(first)
        timing.apply(second)
        assert _relative_timestamps(second) == pytest.approx([8.0])

    @pytest.mark.sanity
    def test_waits_for_insertion_lane_predecessor_with_unequal_durations(self):
        """Lane order follows placement, so the third session waits for the first.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps_and_durations([0.0], [100.0]),
            _graph_with_timestamps_and_durations([0.0], [1.0]),
            _graph_with_timestamps_and_durations([0.0], [1.0]),
        ]
        timing = TraceSessionTiming(max_concurrent_sessions=2)
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[2]) == pytest.approx([100.0])


class TestTraceSessionTimingMinMaxConcurrentSessions:
    @pytest.mark.smoke
    def test_min_pulls_sequential_trace(self):
        """min packs a sequential trace onto N lanes.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([20.0, 30.0]),
            _graph_with_timestamps([40.0, 50.0]),
        ]
        timing = TraceSessionTiming(
            min_concurrent_sessions=2, max_concurrent_sessions=4
        )
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[2]) == pytest.approx([10.0, 20.0])

    @pytest.mark.smoke
    def test_max_delays_simultaneous_trace(self):
        """max staggers sessions that all start together.

        ## WRITTEN BY AI ##
        """
        sessions = [
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
            _graph_with_timestamps([0.0, 10.0]),
        ]
        timing = TraceSessionTiming(
            min_concurrent_sessions=2, max_concurrent_sessions=4
        )
        for session in sessions:
            timing.apply(session)
        assert _relative_timestamps(sessions[0]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[1]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[2]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[3]) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(sessions[4]) == pytest.approx([10.0, 20.0])


class TestTraceSessionTimingTimeScale:
    @pytest.mark.smoke
    def test_scales_after_wait_caps(self):
        """Wait caps run in original seconds; time_scale multiplies the result.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, 1450.0])
        TraceSessionTiming(max_wait=30.0, time_scale=2.0).apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 20.0, 80.0])

    @pytest.mark.smoke
    def test_scales_without_caps(self):
        """time_scale alone multiplies original relative timestamps.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, 100.0])
        TraceSessionTiming(time_scale=2.0).apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 20.0, 200.0])

    @pytest.mark.smoke
    def test_default_time_scale_is_noop(self):
        """Default time_scale leaves timestamps unchanged.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, 1450.0])
        TraceSessionTiming().apply(graph)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 10.0, 1450.0])


class TestShiftGraphTimestamps:
    @pytest.mark.smoke
    def test_adds_offset_to_timed_turns(self):
        """Sequential copies shift the packed pass by the previous pass end.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0, None, 40.0])
        shift_graph_timestamps(graph, 40.0)
        timestamps = _relative_timestamps(graph)
        assert timestamps[0] == pytest.approx(40.0)
        assert timestamps[1] == pytest.approx(50.0)
        assert timestamps[2] is None
        assert timestamps[3] == pytest.approx(80.0)

    @pytest.mark.smoke
    def test_zero_offset_is_noop(self):
        """Zero offset leaves timestamps unchanged.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, 10.0])
        shift_graph_timestamps(graph, 0.0)
        assert _relative_timestamps(graph) == pytest.approx([0.0, 10.0])

    @pytest.mark.smoke
    def test_graph_max_timestamp_ignores_missing(self):
        """Max timestamp skips turns without a relative timestamp.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([0.0, None, 40.0])
        assert graph_max_timestamp(graph) == pytest.approx(40.0)

    @pytest.mark.smoke
    def test_graph_min_timestamp_ignores_missing(self):
        """Min timestamp skips turns without a relative timestamp.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_timestamps([10.0, None, 40.0])
        assert graph_min_timestamp(graph) == pytest.approx(10.0)


class TestPackAfterCopyPlacement:
    @pytest.mark.sanity
    def test_later_copy_fills_open_lanes(self):
        """min_concurrent_sessions packs after copies are placed.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([0.0, 10.0])
        packer = TraceSessionTiming(min_concurrent_sessions=2)
        TraceSessionTiming().apply_wait_caps(first)
        shift_graph_timestamps(first, 0.0)
        packer.apply_pack(first)
        TraceSessionTiming().apply_wait_caps(second)
        shift_graph_timestamps(second, 10.0)
        packer.apply_pack(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(second) == pytest.approx([0.0, 10.0])

    @pytest.mark.sanity
    def test_overlaid_later_sessions_fill_lanes(self):
        """copy_offset=0 overlay is packed so later sessions fill lanes.

        ## WRITTEN BY AI ##
        """
        copy0_first = _graph_with_timestamps([0.0, 10.0])
        copy0_second = _graph_with_timestamps([20.0, 30.0])
        copy1_first = _graph_with_timestamps([0.0, 10.0])
        copy1_second = _graph_with_timestamps([20.0, 30.0])
        packer = TraceSessionTiming(min_concurrent_sessions=2)
        for session, offset in (
            (copy0_first, 0.0),
            (copy0_second, 0.0),
            (copy1_first, 0.0),
            (copy1_second, 0.0),
        ):
            TraceSessionTiming().apply_wait_caps(session)
            shift_graph_timestamps(session, offset)
            packer.apply_pack(session)
        assert _relative_timestamps(copy0_first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(copy0_second) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(copy1_first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(copy1_second) == pytest.approx([10.0, 20.0])

    @pytest.mark.sanity
    def test_later_copy_delayed_when_max_one(self):
        """A second copy placed at the prior end is delayed when max=1.

        ## WRITTEN BY AI ##
        """
        first = _graph_with_timestamps([0.0, 10.0])
        second = _graph_with_timestamps([0.0, 10.0])
        packer = TraceSessionTiming(max_concurrent_sessions=1)
        TraceSessionTiming().apply_wait_caps(first)
        shift_graph_timestamps(first, 0.0)
        packer.apply_pack(first)
        TraceSessionTiming().apply_wait_caps(second)
        shift_graph_timestamps(second, 10.0)
        packer.apply_pack(second)
        assert _relative_timestamps(first) == pytest.approx([0.0, 10.0])
        assert _relative_timestamps(second) == pytest.approx([10.0, 20.0])


class TestDeriveRequeueDelays:
    """Derive between-turn delays from the trace timeline.

    ## WRITTEN BY AI ##
    """

    @pytest.mark.sanity
    def test_linear_chain_writes_delay_on_parent(self):
        """Each gap is stored on the parent that unlocks the next turn.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_parent_chain([0.0, 5.0, 12.0], [1.0, 2.0, 3.0])

        derive_requeue_delays(graph)

        assert graph.turns[0].columns["requeue_delay_column"] == pytest.approx([4.0])
        assert graph.turns[1].columns["requeue_delay_column"] == pytest.approx([5.0])
        assert "requeue_delay_column" not in graph.turns[2].columns

    @pytest.mark.sanity
    def test_zero_and_negative_gaps_are_omitted(self):
        """A child that starts inside its parent's duration gets no delay.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_parent_chain([0.0, 3.0, 4.0], [5.0, 1.0, 0.0])

        derive_requeue_delays(graph)

        assert "requeue_delay_column" not in graph.turns[0].columns
        assert "requeue_delay_column" not in graph.turns[1].columns

    @pytest.mark.sanity
    def test_missing_duration_uses_timestamp_gap(self):
        """Without durations, the full timestamp delta becomes the delay.

        ## WRITTEN BY AI ##
        """
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="n0",
                    columns={"relative_timestamp_column": [0.0]},
                ),
                ConversationTurnData(
                    node_id="n1",
                    parents=[ConversationParentRef(parent_node_id="n0")],
                    columns={"relative_timestamp_column": [5.0]},
                ),
            ]
        )

        derive_requeue_delays(graph)

        assert graph.turns[0].columns["requeue_delay_column"] == pytest.approx([5.0])

    @pytest.mark.sanity
    def test_join_uses_latest_parent_end(self):
        """A join gap is measured from the last recorded parent end.

        ## WRITTEN BY AI ##
        """
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="a",
                    columns={
                        "relative_timestamp_column": [0.0],
                        "request_duration_column": [1.0],
                    },
                ),
                ConversationTurnData(
                    node_id="b",
                    columns={
                        "relative_timestamp_column": [5.0],
                        "request_duration_column": [2.0],
                    },
                ),
                ConversationTurnData(
                    node_id="j",
                    parents=[
                        ConversationParentRef(parent_node_id="a"),
                        ConversationParentRef(parent_node_id="b"),
                    ],
                    columns={"relative_timestamp_column": [9.0]},
                ),
            ]
        )

        derive_requeue_delays(graph)

        assert graph.turns[0].columns["requeue_delay_column"] == pytest.approx([2.0])
        assert graph.turns[1].columns["requeue_delay_column"] == pytest.approx([2.0])

    @pytest.mark.sanity
    def test_fan_out_uses_smallest_positive_gap(self):
        """A fork keeps the earliest branch's think time on the parent.

        ## WRITTEN BY AI ##
        """
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="p",
                    columns={
                        "relative_timestamp_column": [0.0],
                        "request_duration_column": [1.0],
                    },
                ),
                ConversationTurnData(
                    node_id="a",
                    parents=[ConversationParentRef(parent_node_id="p")],
                    columns={"relative_timestamp_column": [3.0]},
                ),
                ConversationTurnData(
                    node_id="b",
                    parents=[ConversationParentRef(parent_node_id="p")],
                    columns={"relative_timestamp_column": [9.0]},
                ),
            ]
        )

        derive_requeue_delays(graph)

        assert graph.turns[0].columns["requeue_delay_column"] == pytest.approx([2.0])

    @pytest.mark.sanity
    def test_explicit_delay_is_preserved(self):
        """An explicit requeue_delay column wins over a derived value.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_parent_chain([0.0, 5.0], [1.0, 1.0])
        graph.turns[0].columns["requeue_delay_column"] = [99.0]

        derive_requeue_delays(graph)

        assert graph.turns[0].columns["requeue_delay_column"] == [99.0]
        assert "requeue_delay_column" not in graph.turns[1].columns

    @pytest.mark.sanity
    def test_explicit_parent_settings_delay_is_preserved(self):
        """An explicit parent requeue_delay setting wins over a derived value.

        ## WRITTEN BY AI ##
        """
        graph = _graph_with_parent_chain([0.0, 5.0], [1.0, 1.0])
        graph.turns[0].settings = RequestSettings(requeue_delay=42.0)

        derive_requeue_delays(graph)

        parent_settings = graph.turns[0].settings
        assert parent_settings is not None
        assert "requeue_delay_column" not in graph.turns[0].columns
        assert parent_settings.requeue_delay == pytest.approx(42.0)
        assert "requeue_delay_column" not in graph.turns[1].columns

    @pytest.mark.sanity
    def test_dangling_parent_is_skipped(self):
        """A parent reference outside the graph does not produce a delay.

        ## WRITTEN BY AI ##
        """
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="n0",
                    parents=[ConversationParentRef(parent_node_id="missing")],
                    columns={"relative_timestamp_column": [5.0]},
                ),
            ]
        )

        derive_requeue_delays(graph)

        assert "requeue_delay_column" not in graph.turns[0].columns

    @pytest.mark.sanity
    def test_child_before_parent_is_order_independent(self):
        """Turn list order does not affect the derived parent delay.

        ## WRITTEN BY AI ##
        """
        graph = ConversationGraphData(
            turns=[
                ConversationTurnData(
                    node_id="n1",
                    parents=[ConversationParentRef(parent_node_id="n0")],
                    columns={"relative_timestamp_column": [5.0]},
                ),
                ConversationTurnData(
                    node_id="n0",
                    columns={
                        "relative_timestamp_column": [0.0],
                        "request_duration_column": [1.0],
                    },
                ),
            ]
        )

        derive_requeue_delays(graph)

        n0 = next(turn for turn in graph.turns if turn.node_id == "n0")
        assert n0.columns["requeue_delay_column"] == pytest.approx([4.0])
