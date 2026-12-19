"""
OpenAI HTTP backend implementation for GuideLLM.

Provides HTTP-based backend for OpenAI-compatible servers including OpenAI API,
vLLM servers, and other compatible inference engines. Supports text and chat
completions with streaming, authentication, and multimodal capabilities.
Handles request formatting, response parsing, error handling, and token usage
tracking with flexible parameter customization.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import httpx2

from guidellm.backends.backend import Backend
from guidellm.backends.openai.common import FALLBACK_TIMEOUT
from guidellm.backends.openai.request_handlers import (
    OpenAIRequestHandler,
    OpenAIRequestHandlerFactory,
)
from guidellm.schemas import (
    GenerationRequest,
    GenerationRequestArguments,
    GenerationResponse,
    RequestInfo,
    RequestTimings,
)
from guidellm.schemas.backends import OpenAIHTTPBackendArgs
from guidellm.utils.dict import deep_filter

__all__ = [
    "OpenAIHTTPBackend",
]

_READ_TO_END_TIMEOUT = 1.0  # seconds
_ERROR_BODY_LIMIT = 1000  # bytes of an error response body kept in the error


@Backend.register("openai_http")
class OpenAIHTTPBackend(Backend):
    """
    HTTP backend for OpenAI-compatible servers.

    Supports OpenAI API, vLLM servers, and other compatible endpoints with
    text/chat completions, streaming, authentication, and multimodal inputs.
    Handles request formatting, response parsing, error handling, and token
    usage tracking with flexible parameter customization.

    Example:
    ::
        backend_args = OpenAIHTTPBackendArgs(
            target="http://localhost:8000",
            model="gpt-3.5-turbo",
            api_key="your-api-key",
        )
        backend = OpenAIHTTPBackend(backend_args)

        await backend.process_startup()
        async for response, request_info in backend.resolve(request, info):
            process_response(response)
        await backend.process_shutdown()
    """

    _args: OpenAIHTTPBackendArgs

    def __init__(
        self,
        arguments: OpenAIHTTPBackendArgs,
    ):
        """
        Initialize OpenAI HTTP backend with server configuration.
        """
        super().__init__(arguments)

        # Runtime state
        self._in_process = False
        self._async_client: httpx2.AsyncClient | None = None
        self._read_to_end_tasks: set[asyncio.Task] = set()

    async def process_startup(self):
        """
        Initialize HTTP client and backend resources.

        :raises RuntimeError: If backend is already initialized
        :raises httpx2.RequestError: If HTTP client cannot be created
        """
        if self._in_process:
            raise RuntimeError("Backend already started up for process.")

        self._async_client = httpx2.AsyncClient(
            http2=self._args.http2,
            timeout=httpx2.Timeout(
                FALLBACK_TIMEOUT,
                read=self._args.timeout,
                connect=self._args.timeout_connect,
            ),
            follow_redirects=self._args.follow_redirects,
            verify=self._args.verify,
            # Allow unlimited connections
            limits=httpx2.Limits(
                max_connections=None,
                max_keepalive_connections=None,
                keepalive_expiry=5.0,  # default
            ),
        )
        self._in_process = True

    async def process_shutdown(self):
        """
        Clean up HTTP client and backend resources.

        :raises RuntimeError: If backend was not properly initialized
        :raises httpx2.RequestError: If HTTP client cannot be closed
        """
        if not self._in_process:
            raise RuntimeError("Backend not started up for process.")

        await asyncio.gather(*self._read_to_end_tasks, return_exceptions=True)
        await self._async_client.aclose()  # type: ignore [union-attr]
        self._async_client = None
        self._in_process = False

    async def validate(self):
        """
        Validate backend connectivity and configuration.

        :raises RuntimeError: If backend cannot connect or validate configuration
        """
        if self._async_client is None:
            raise RuntimeError("Backend not started up for process.")

        if not self._args.validate_backend:
            return

        try:
            validate_kwargs: dict[str, Any] = {
                "method": "GET",
                "url": f"{self._args.target}/{self._args.api_routes['/health']}",
            }
            extras = self._args.extras
            validate_kwargs["params"] = extras.params if extras else None
            validate_kwargs["headers"] = self._build_headers(
                extras.headers if extras else None
            )
            response = await self._async_client.request(**validate_kwargs)
            await self._raise_for_status(response)
        except Exception as exc:
            raise RuntimeError(
                "Backend validation request failed. Could not connect to the server "
                "or validate the backend configuration."
            ) from exc

    async def available_models(self) -> list[str]:
        """
        Get available models from the target server.

        :return: List of model identifiers
        :raises httpx2.HTTPError: If models endpoint returns an error
        :raises RuntimeError: If backend is not initialized
        """
        if self._async_client is None:
            raise RuntimeError("Backend not started up for process.")

        target = f"{self._args.target}/{self._args.api_routes['/v1/models']}"
        extras = self._args.extras
        response = await self._async_client.get(
            target,
            params=extras.params if extras else None,
            headers=self._build_headers(extras.headers if extras else None),
        )
        await self._raise_for_status(response)

        return [item["id"] for item in response.json()["data"]]

    async def default_model(self) -> str:
        """
        Get the default model for this backend.

        :return: Model name or None if no model is available
        """
        if self._args.model or not self._in_process:
            return self._args.model

        models = await self.available_models()
        self._args.model = models[0] if models else ""
        return self._args.model

    async def resolve(  # type: ignore[override, misc]
        self,
        request: GenerationRequest,
        request_info: RequestInfo,
        history: list[tuple[GenerationRequest, GenerationResponse | None]]
        | None = None,
    ) -> AsyncIterator[tuple[GenerationResponse | None, RequestInfo]]:
        """
        Process generation request and yield progressive responses.

        Handles request formatting, timing tracking, API communication, and
        response parsing with streaming support.

        :param request: Generation request with content and parameters
        :param request_info: Request tracking info updated with timing metadata
        :param history: Conversation history (currently not supported)
        :raises NotImplementedError: If history is provided
        :raises RuntimeError: If backend is not initialized
        :raises ValueError: If request type is unsupported
        :yields: Tuples of (response, updated_request_info) as generation progresses
        """
        if self._async_client is None:
            raise RuntimeError("Backend not started up for process.")

        (
            request_handler,
            arguments,
            request_kwargs,
        ) = await self._prepare_resolve_request(request, history)

        if not arguments.stream:
            async for item in self._resolve_non_streaming(
                request, request_info, request_handler, arguments, request_kwargs
            ):
                yield item
            return

        async for item in self._resolve_streaming(
            request, request_info, request_handler, arguments, request_kwargs
        ):
            yield item

    async def _prepare_resolve_request(
        self,
        request: GenerationRequest,
        history: list[tuple[GenerationRequest, GenerationResponse | None]]
        | None = None,
    ) -> tuple[
        OpenAIRequestHandler,
        GenerationRequestArguments,
        dict[str, Any],
    ]:
        """
        Build the request handler, format arguments, and prepare HTTP kwargs.

        :param request: Generation request with content and parameters
        :param history: Optional conversation history for multi-turn requests
        :return: Tuple of (request_handler, formatted_arguments, http_kwargs)
        :raises ValueError: If request format is unsupported
        """
        if (
            request_path := self._args.api_routes.get(self._args.request_format)
        ) is None:
            raise ValueError(
                f"Unsupported request format '{self._args.request_format}'"
            )

        request_handler = OpenAIRequestHandlerFactory.create(
            self._args.request_format,
        )
        arguments: GenerationRequestArguments = request_handler.format(
            data=request,
            history=history,
            model=(await self.default_model()),
            stream=self._args.stream,
            extras=self._args.extras,
            max_tokens=self._args.max_tokens,
            server_history=self._args.server_history,
            multiturn_reasoning=self._args.multiturn_reasoning,
            audio_output_sample_rate=self._args.audio_output_sample_rate,
            audio_output_channels=self._args.audio_output_channels,
        )

        request_url = f"{self._args.target}/{request_path}"
        request_files = (
            {
                key: tuple(value) if isinstance(value, list) else value
                for key, value in arguments.files.items()
            }
            if arguments.files
            else None
        )
        # Omit `None` from output JSON
        deep_filter(arguments.body or {}, lambda _, v: v is not None)
        request_json = arguments.body if not request_files else None
        request_data = arguments.body if request_files else None

        request_kwargs: dict[str, Any] = {
            "url": request_url,
            "method": arguments.method or "POST",
            "params": arguments.params,
            "headers": self._build_headers(arguments.headers),
            "json": request_json,
            "data": request_data,
            "files": request_files,
        }

        return request_handler, arguments, request_kwargs

    async def _resolve_non_streaming(
        self,
        request: GenerationRequest,
        request_info: RequestInfo,
        request_handler: OpenAIRequestHandler,
        arguments: GenerationRequestArguments,
        request_kwargs: dict[str, Any],
    ) -> AsyncIterator[tuple[GenerationResponse | None, RequestInfo]]:
        """
        Handle a non-streaming generation request.

        :param request: The original generation request
        :param request_info: Request tracking info updated with timing metadata
        :param request_handler: Handler for compiling the response
        :param arguments: Formatted request arguments
        :param request_kwargs: Prepared HTTP request keyword arguments
        :yields: Single (response, request_info) tuple
        """
        if self._async_client is None:
            raise RuntimeError("Backend not started up for process.")

        # This timestamp is overridden if a trace event is handled
        request_info.timings.request_start = time.time()
        response = await self._async_client.request(
            **request_kwargs,
            extensions={"trace": self._trace_request_start(request_info)},
        )
        request_info.timings.request_end = time.time()
        await self._raise_for_status(response)

        request_handler.set_response_headers(response.headers)
        data: Any = (
            response.content if request_handler.raw_response else response.json()
        )

        async_compiler: Callable[..., Awaitable[GenerationResponse]] | None = getattr(
            request_handler,
            "compile_non_streaming_async",
            None,
        )
        if async_compiler is None:
            gen_response = request_handler.compile_non_streaming(
                request,
                arguments,
                data,
            )
        else:
            gen_response = await async_compiler(request, arguments, data)

        request_handler.post_validation(gen_response)
        self._update_audio_response_timings(
            gen_response,
            request_info.timings,
            request_handler,
        )
        try:
            self._check_tool_call_expectations(request, gen_response)
        except asyncio.CancelledError:
            yield gen_response, request_info
            raise
        yield gen_response, request_info

    async def _resolve_streaming(
        self,
        request: GenerationRequest,
        request_info: RequestInfo,
        request_handler: OpenAIRequestHandler,
        arguments: GenerationRequestArguments,
        request_kwargs: dict[str, Any],
    ) -> AsyncIterator[tuple[GenerationResponse | None, RequestInfo]]:
        """
        Handle a streaming generation request with progressive timing updates.

        :param request: The original generation request
        :param request_info: Request tracking info updated with timing metadata
        :param request_handler: Handler for processing stream lines and compiling
        :param arguments: Formatted request arguments
        :param request_kwargs: Prepared HTTP request keyword arguments
        :yields: Tuples of (response, request_info) as generation progresses
        """
        if self._async_client is None:
            raise RuntimeError("Backend not started up for process.")

        try:
            # This timestamp is overridden if a trace event is handled.
            request_info.timings.request_start = time.time()

            stream = await self._async_client.send(
                self._async_client.build_request(
                    **request_kwargs,
                    extensions={"trace": self._trace_request_start(request_info)},
                ),
                stream=True,
            )
            end_reached = False
            chunks: AsyncIterator[str | bytes] = (
                self._aiter_raw_bytes(stream)
                if request_handler.raw_streaming
                else self._aiter_lines(stream)
            )

            try:
                await self._raise_for_status(stream)
                request_handler.set_response_headers(stream.headers)

                async for chunk in chunks:
                    stream.raise_for_status()
                    iter_time = time.time()
                    iterations = self._process_streaming_chunk(
                        request_handler,
                        request_info.timings,
                        chunk,
                        iter_time,
                    )

                    if iterations is None or iterations <= 0 or end_reached:
                        end_reached = end_reached or iterations is None
                        if end_reached:
                            # Stop after the handler signals completion. Cleanup
                            # drains remaining HTTP/1.1 response data.
                            break
                        continue

                    if request_info.timings.first_token_iteration is None:
                        request_info.timings.first_token_iteration = iter_time
                        request_info.timings.token_iterations = 0
                        yield None, request_info

                    # TTFOT: record the first content (non-reasoning) token.
                    # For non-reasoning models this fires on the same iteration
                    # as first_token_iteration, making TTFOT == TTFT.
                    if (
                        request_info.timings.first_output_token_iteration is None
                        and request_handler.last_iteration_had_content
                    ):
                        request_info.timings.first_output_token_iteration = iter_time

                    request_info.timings.last_token_iteration = iter_time
                    request_info.timings.token_iterations += iterations

                request_info.timings.request_end = time.time()
            finally:
                await self._close_stream(stream, chunks, end_reached)

            request_handler.mark_stream_complete()
            async_compiler: Callable[..., Awaitable[GenerationResponse]] | None = (
                getattr(request_handler, "compile_streaming_async", None)
            )
            if async_compiler is None:
                gen_response = request_handler.compile_streaming(request, arguments)
            else:
                gen_response = await async_compiler(request, arguments)

            request_handler.post_validation(gen_response)
            self._update_audio_response_timings(
                gen_response,
                request_info.timings,
                request_handler,
            )
            self._check_tool_call_expectations(request, gen_response)
            yield gen_response, request_info
        except asyncio.CancelledError as err:
            # Yield the current result before propagating cancellation.
            gen_response = request_handler.compile_streaming(request, arguments)
            self._update_audio_response_timings(
                gen_response,
                request_info.timings,
                request_handler,
            )
            yield gen_response, request_info
            raise err

    @staticmethod
    def _update_audio_response_timings(
        response: GenerationResponse,
        timings: RequestTimings,
        request_handler: OpenAIRequestHandler,
    ) -> None:
        """Calculate audio timing metrics from HTTP request timings.

        :param response: Compiled generation response.
        :param timings: Timings recorded by the HTTP backend.
        :param request_handler: Handler specifying the chat audio RTF boundary.
        :return: None.
        """
        request_start = timings.request_start

        if request_start is not None and timings.first_audio_iteration is not None:
            response.output_metrics.audio_ttfp_ms = 1000 * (
                timings.first_audio_iteration - request_start
            )

        duration = response.output_metrics.audio_seconds
        if duration is None or duration <= 0:
            return
        if request_start is None:
            return

        audio_end = timings.request_end
        if (
            request_handler.audio_rtf_uses_last_audio_payload
            and timings.last_audio_iteration is not None
        ):
            audio_end = timings.last_audio_iteration

        if audio_end is not None:
            response.output_metrics.audio_rtf = (audio_end - request_start) / duration

    @staticmethod
    def _process_streaming_chunk(
        request_handler: OpenAIRequestHandler,
        request_timings: RequestTimings,
        chunk: str | bytes,
        iter_time: float,
    ) -> int | None:
        """
        Update the streaming chunk timings.

        :param request_handler: Handler of the streaming request.
        :param request_timings: Request timings state that should be updated.
        :param chunk: The data can be either raw audio bytes or decoded response line.
        :param iter_time: Recorded arrival timestamp for this chunk.
        :return: Handler iteration counter or None if stream is complete.
        """
        request_handler.set_streaming_arrival_time(iter_time)

        if request_timings.first_request_iteration is None:
            request_timings.first_request_iteration = iter_time
        request_timings.last_request_iteration = iter_time
        request_timings.request_iterations += 1

        if isinstance(chunk, bytes):
            iterations = request_handler.add_streaming_chunk(chunk)
        else:
            iterations = request_handler.add_streaming_line(chunk)

        if request_handler.last_iteration_had_audio:
            if request_timings.first_audio_iteration is None:
                request_timings.first_audio_iteration = iter_time
            request_timings.last_audio_iteration = iter_time
        return iterations

    @staticmethod
    async def _raise_for_status(response: httpx2.Response) -> None:
        """
        Raise for an error status, keeping the server's response body in the error.

        :param response: HTTP response to check; at most the first
            _ERROR_BODY_LIMIT bytes of a streamed body are read
        :raises httpx2.HTTPStatusError: If the response status is not a success
        """
        try:
            response.raise_for_status()
        except httpx2.HTTPStatusError as err:
            raw = b""
            try:
                async with contextlib.aclosing(response.aiter_bytes()) as chunks:
                    async for chunk in chunks:
                        raw += chunk
                        if len(raw) >= _ERROR_BODY_LIMIT:
                            break
            except (httpx2.HTTPError, httpx2.StreamError):
                raise err from None
            # The decoder is not flushed, so a multi-byte character split at the
            # limit is left out instead of escaped
            decoder = codecs.getincrementaldecoder("utf-8")(errors="backslashreplace")
            body = decoder.decode(raw[:_ERROR_BODY_LIMIT]).strip()
            if not body:
                raise
            raise httpx2.HTTPStatusError(
                f"{err}\nResponse body: {body}",
                request=err.request,
                response=err.response,
            ) from err

    async def _aiter_lines(self, stream: httpx2.Response) -> AsyncIterator[str]:
        """
        Asynchronously iterate over the SSE lines of an HTTP response stream.

        Lines end at ``\\n`` (a trailing ``\\r`` is dropped). ``aiter_lines``
        also breaks lines on characters such as U+2028, which JSON allows
        unescaped inside strings, and so cut ``data:`` lines apart. The lines
        of an event are yielded when the blank line that dispatches the event
        arrives, or when the stream ends.

        :param stream: HTTP response object with streaming content
        :yield: Non-blank lines of the response stream, without line endings
        """
        # Each read is appended to one buffer. Complete lines are cut from its
        # front, and the bytes they used are dropped once per read, so each
        # byte is copied a fixed number of times. `scanned` marks how far the
        # buffer has been searched for "\n": a long line that arrives over many
        # reads is searched once, not again from its start on every read.
        # Splitting bytes on "\n" before decoding is safe because "\n" never
        # occurs inside a multi-byte UTF-8 character.
        buffer = bytearray()
        event: list[str] = []
        scanned = 0
        async for chunk in stream.aiter_bytes():
            buffer += chunk
            start = 0
            while (end := buffer.find(b"\n", scanned)) != -1:
                line = buffer[start:end].rstrip(b"\r")
                start = scanned = end + 1
                if line and not line.isspace():
                    event.append(line.decode("utf-8", errors="replace"))
                    continue
                # A blank line dispatches the event.
                for event_line in event:
                    yield event_line
                event.clear()
            del buffer[:start]
            scanned = len(buffer)
        line = buffer.rstrip(b"\r")
        if line and not line.isspace():
            event.append(line.decode("utf-8", errors="replace"))
        for event_line in event:
            yield event_line

    async def _aiter_raw_bytes(self, stream: httpx2.Response) -> AsyncIterator[bytes]:
        """
        Asynchronously iterate over raw bytes chunks in an HTTP response stream.

        :param stream: HTTP response object with streaming content
        :yield: Raw bytes chunks as they arrive
        """
        async for chunk in stream.aiter_bytes():
            if chunk:  # skip empty keep-alive chunks
                yield chunk

    async def _close_stream(
        self,
        stream: httpx2.Response,
        lines: AsyncIterator[str | bytes],
        end_reached: bool,
    ) -> None:
        """Close a response, or read the rest of it in a task after its final event."""
        if not end_reached or stream.http_version != "HTTP/1.1":
            await stream.aclose()
            return
        task = asyncio.create_task(self._read_to_end(stream, lines))
        self._read_to_end_tasks.add(task)
        task.add_done_callback(self._read_to_end_tasks.discard)

    @staticmethod
    async def _read_to_end(
        stream: httpx2.Response, lines: AsyncIterator[str | bytes]
    ) -> None:
        """Read the rest of a response within the time limit, then close it."""

        async def consume() -> None:
            async for _ in lines:
                pass

        try:
            with contextlib.suppress(asyncio.TimeoutError, httpx2.HTTPError):
                await asyncio.wait_for(consume(), timeout=_READ_TO_END_TIMEOUT)
        finally:
            await stream.aclose()

    @staticmethod
    def _trace_request_start(
        request_info: RequestInfo,
    ) -> Callable[[str, dict[str, Any]], Awaitable[None]]:
        """Return a trace hook that sets ``request_start`` at the first header write."""
        recorded = False

        async def trace(event_name: str, info: dict[str, Any]) -> None:
            nonlocal recorded
            if recorded or not event_name.endswith(".send_request_headers.started"):
                return
            request = info.get("request")
            if request is not None and request.method == b"CONNECT":
                return
            recorded = True
            request_info.timings.request_start = time.time()

        return trace

    def _build_headers(
        self, existing_headers: dict[str, str] | None = None
    ) -> dict[str, str] | None:
        """
        Build headers dictionary with bearer token authentication.

        Merges the Authorization bearer token header (if api_key is set) with any
        existing headers. User-provided headers take precedence over the bearer token.

        :param existing_headers: Optional existing headers to merge with
        :return: Dictionary of headers with bearer token included if api_key is set
        """
        headers: dict[str, str] = {}

        # Add bearer token if api_key is set
        if self._args.api_key:
            token = self._args.api_key.get_secret_value()
            headers["Authorization"] = f"Bearer {token}"

        # Merge with existing headers (user headers take precedence)
        if existing_headers:
            headers = {**headers, **existing_headers}

        return headers or None

    def _check_tool_call_expectations(
        self,
        request: GenerationRequest,
        response: GenerationResponse,
    ) -> None:
        """Validate that a tool-call turn actually produced tool calls.

        Called before the final yield in ``resolve`` so that any raised
        exception prevents the normal yield and is instead handled by the
        ``except`` block (which yields the response once before propagating).
        When the request expected a tool call but the model didn't produce one,
        raises an exception according to ``tool_call_missing_behavior``:

        * ``ignore_continue`` -- no-op; the conversation proceeds normally.
        * ``ignore_stop`` -- raises :class:`asyncio.CancelledError` so the
          worker cancels remaining turns.
        * ``error_stop`` -- raises :class:`ValueError` so the worker marks
          the current turn as errored and cancels remaining turns.

        :param request: The generation request that was resolved.
        :param response: The compiled response from the model.
        """
        if request.turn_type != "client_tool_call" or response.tool_calls:
            return

        behavior = self._args.tool_call_missing_behavior
        if behavior == "ignore_continue":
            pass
        elif behavior == "ignore_stop":
            raise asyncio.CancelledError("Expected tool call but model produced none")
        elif behavior == "error_stop":
            raise ValueError("Expected tool call but model produced none")
