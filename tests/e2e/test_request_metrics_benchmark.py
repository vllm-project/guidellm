"""Check server-reported metrics through the OpenAI backend and JSON report."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.e2e.conftest import E2EServer, start_mock_server
from tests.e2e.utils import (
    GuidellmClient,
    assert_no_python_exceptions,
    load_benchmark_report,
)


@pytest.fixture(scope="module")
def server(e2e_server_kind: str) -> Iterator[E2EServer]:
    """
    Mock server that reports timing and detailed speculative decoding metrics.

    ## WRITTEN BY AI ##
    """
    if e2e_server_kind == "llm-d":
        pytest.skip("Deterministic per-request metrics require the mock server")
    handle = start_mock_server(
        ttft_ms=11,
        itl_ms=1,
        output_tokens=10,
        ttft_ms_std=0.0,
        itl_ms_std=0.0,
        output_tokens_std=0.0,
        enable_per_request_metrics=True,
        per_request_spec_decode_metrics="detailed",
        num_speculative_tokens=3,
        spec_acceptance=[0, 1, 3, 2],
    )
    try:
        yield handle
    finally:
        handle.stop()


@pytest.mark.sanity
@pytest.mark.timeout(90)
@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/completions"])
@pytest.mark.parametrize("stream", [True, False])
def test_request_metrics(
    server: E2EServer, tmp_path: Path, endpoint: str, stream: bool
):
    """
    Preserve detailed metrics for every successful request.

    ## WRITTEN BY AI ##
    """
    client = GuidellmClient(target=server.get_url(), output_dir=tmp_path)
    client.start_benchmark(
        backend=(
            f"kind=openai_http,target={server.get_url()},"
            f"request_format={endpoint},stream={str(stream).lower()}"
        ),
        data="kind=synthetic_text,prompt_tokens=64,output_tokens=10",
        max_requests=3,
    )
    client.wait_for_completion(timeout=60)
    assert_no_python_exceptions(client.stderr)

    report = load_benchmark_report(tmp_path / client.outputs)
    requests = report["benchmarks"][0]["requests"]["successful"]
    assert len(requests) == 3
    for request in requests:
        assert request["output_tokens"] == 10
        metrics = request["response_metrics"]
        assert metrics["time_to_first_token_ms"] == 11
        assert metrics["time_to_first_content_token_ms"] == (11 if stream else None)
        assert metrics["generation_time_ms"] == 9
        assert metrics["queue_time_ms"] == 0.0
        assert metrics["mean_itl_ms"] == 1
        assert metrics["tokens_per_second"] == 500
        assert metrics["speculative_decoding"] == {
            "mean_acceptance_length": 2.25,
            "draft_acceptance_rate": pytest.approx(5 / 12),
            "acceptance_histogram": [1, 2, 0, 1],
            "num_spec_steps": 4,
            "num_accepted_draft_tokens": 5,
            "num_draft_tokens": 12,
            "num_spec_tokens": 3,
            "num_verified_draft_tokens": 12,
            "per_step_accepted": [0, 1, 3, 1],
            "per_step_drafted": [3] * 4,
            "per_step_verified": [3] * 4,
        }
