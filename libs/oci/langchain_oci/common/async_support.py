# Copyright (c) 2024 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Async support utilities for OCI Generative AI.

This module provides async HTTP request handling for OCI services,
enabling true async/await support without thread pool wrappers.

When the installed ``oci`` SDK ships the native
``AsyncGenerativeAiInferenceClient`` (aiohttp-based), all operations
delegate to it so signing, retries, and error handling come from the SDK.
Older SDKs fall back to the aiohttp transport implemented here.
"""

import json
import logging
import ssl
from contextlib import asynccontextmanager
from typing import (
    Any,
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Optional,
    Tuple,
    cast,
)

import aiohttp
import certifi
import requests
from oci.exceptions import ServiceError

from langchain_oci.common.auth import Seconds, TimeoutSpec, _resolve_timeout

logger = logging.getLogger(__name__)


def _load_native_async_client_cls() -> Optional[type]:
    """Return the SDK's native async GenAI client class, or None.

    ``AsyncGenerativeAiInferenceClient`` ships in ``oci>=2.185.0``, which is
    this package's floor on Python 3.10+. Python 3.9 keeps the older floor
    (oci 2.185's pyOpenSSL requirement excludes 3.9.0/3.9.1), so on 3.9 an
    SDK without the class is still possible; callers then use the fallback
    aiohttp transport in this module.
    """
    try:
        from oci.generative_ai_inference import AsyncGenerativeAiInferenceClient
    except (ImportError, AttributeError):
        return None
    return AsyncGenerativeAiInferenceClient


def _service_error_body(error: ServiceError) -> str:
    """Rebuild the OCI error envelope from a ServiceError.

    The REST fallback surfaces the raw response body as
    :attr:`OCIAsyncRequestError.body`. The SDK does not keep that body as a
    string, but ``ServiceError.__init__`` merges the deserialized payload
    into its ``args[0]`` details dict (alongside ``code``/``message``,
    ``opc-request-id``, ``operation_name`` ...). Serialising that dict keeps
    every field the service returned -- including OpenAI-style nested
    ``{"error": {...}}`` bodies whose top-level ``code``/``message`` are
    ``None`` -- so structured handling such as the parameter-compatibility
    retry in ``common/param_compat.py`` behaves identically on both
    transports, and diagnostics are never reduced to ``null``/``null``.
    """
    details = error.args[0] if error.args and isinstance(error.args[0], dict) else {}
    body: Dict[str, Any] = dict(details)
    body.setdefault("code", error.code)
    body.setdefault("message", error.message)
    return json.dumps(body, default=str)


def _get_oci_genai_api_version() -> str:
    """Get OCI GenAI API version, attempting to detect from SDK.

    Falls back to known version if detection fails.
    """
    try:
        from oci.generative_ai_inference import GenerativeAiInferenceClient

        # Try to get version from client class if available
        if hasattr(GenerativeAiInferenceClient, "API_VERSION"):
            return GenerativeAiInferenceClient.API_VERSION
    except ImportError:
        pass
    # Fallback to known version
    # See: oci/generative_ai_inference/generative_ai_inference_client.py
    return "20231130"


OCI_GENAI_API_VERSION = _get_oci_genai_api_version()


def sync_client_retry_strategy(client: Any) -> Optional[Any]:
    """Return the retry strategy the sync SDK client was built with.

    The async client is derived from the sync one, so it has to retry the
    same way (``max_retries`` on the model sets the sync client's strategy).
    Anything that is not an SDK retry strategy -- for example the attribute
    of a mocked or hand-written client -- is ignored, which leaves the SDK
    default in place.
    """
    from oci import retry

    strategy = getattr(client, "retry_strategy", None)
    if isinstance(
        strategy, (retry.NoneRetryStrategy, retry.ExponentialBackoffRetryStrategyBase)
    ):
        return strategy
    return None


def sync_client_timeout(client: Any) -> Optional[TimeoutSpec]:
    """Return the ``(connect, read)`` timeout the sync SDK client was built with.

    The async client shares the sync client's timeout (``timeout`` on the
    model sets it). Anything that is not a number of seconds or a pair of
    them -- for example the attribute of a mocked or hand-written client --
    is ignored, which leaves the default in place.
    """
    timeout = getattr(getattr(client, "base_client", None), "timeout", None)
    if _is_seconds(timeout):
        return cast(Seconds, timeout)
    if (
        isinstance(timeout, tuple)
        and len(timeout) == 2
        and all(_is_seconds(value) for value in timeout)
    ):
        return cast(Tuple[Seconds, Seconds], timeout)
    return None


def _is_seconds(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class OCIAsyncRequestError(RuntimeError):
    """Non-200 response from the async OCI GenAI REST call.

    Subclasses ``RuntimeError`` (the exception previously raised here) so
    existing ``except RuntimeError`` handlers keep working, while exposing
    the HTTP ``status`` and raw response ``body`` for structured handling —
    e.g. the parameter-compatibility retry in the async chat paths.
    """

    def __init__(self, status: int, body: str):
        super().__init__(f"OCI GenAI request failed with status {status}: {body}")
        self.status = status
        self.body = body


class OCIAsyncClient:
    """Async HTTP client for OCI Generative AI services.

    When the installed ``oci`` SDK provides the native
    ``AsyncGenerativeAiInferenceClient``, every operation delegates to it
    (constructed with ``skip_deserialization=True`` so responses stay the
    camelCase wire dicts this module has always yielded). On older SDKs the
    client signs and sends requests itself with aiohttp.

    The client reuses aiohttp.ClientSession for connection pooling and
    performance. Call close() or use as async context manager to cleanup.

    Timeouts follow the sync client: ``timeout`` (or the
    ``OCI_REQUEST_TIMEOUT`` environment variable) resolves through
    :func:`langchain_oci.common.auth._resolve_timeout` to a
    ``(connect, read)`` pair -- ``(10, 240)`` by default -- and is passed
    to the native client at construction. The fallback transport applies
    the same pair as separate connect and socket-read limits, with no
    limit on the total duration, so a stream that keeps delivering chunks
    is never cut off; a per-call ``timeout`` replaces the read limit.

    Retries follow the sync client too: ``retry_strategy`` is passed to the
    native client, so ``max_retries`` on the model applies to async calls.
    The fallback transport, used only with SDKs that lack the native async
    client, has never retried and ignores it.
    """

    def __init__(
        self,
        service_endpoint: str,
        signer: Any,
        config: Optional[Dict[str, Any]] = None,
        timeout: Optional[TimeoutSpec] = None,
        retry_strategy: Optional[Any] = None,
    ):
        """Initialize the async client.

        Args:
            service_endpoint: The OCI service endpoint URL.
            signer: OCI signer for request authentication.
            config: OCI config dictionary (used for API_KEY auth when signer is None).
            timeout: Request timeout -- a read timeout in seconds or a
                ``(connect, read)`` tuple, exactly as accepted by
                ``create_oci_client_kwargs``. Defaults to the
                ``OCI_REQUEST_TIMEOUT`` environment variable, then (10, 240).
                Pass the sync client's ``base_client.timeout`` so both
                transports share one setting.
            retry_strategy: OCI SDK retry strategy for the native async
                client. Pass the sync client's ``retry_strategy`` (see
                :func:`sync_client_retry_strategy`) so both retry alike.
                ``None`` keeps the SDK default.
        """
        self.service_endpoint = service_endpoint.rstrip("/")
        self.signer = signer
        self.config = config or {}
        self.timeout: Tuple[Seconds, Seconds] = _resolve_timeout(timeout)
        self.retry_strategy = retry_strategy
        self._session: Optional[aiohttp.ClientSession] = None
        self._ensure_signer()
        self._native = self._build_native_client()
        # Remember whether the native client is usable at all, so a closed
        # client can be rebuilt lazily (``async with`` reuse) without ever
        # retrying construction on SDKs that lack the class.
        self._native_available = self._native is not None

    def _native_client(self) -> Optional[Any]:
        """Return the native client, rebuilding it after :meth:`close`."""
        if self._native is None and self._native_available:
            self._native = self._build_native_client()
        return self._native

    def _build_native_client(self) -> Optional[Any]:
        """Construct the SDK's native async client when available.

        Mirrors the arguments the sync client was built with (same config,
        signer, endpoint, ``(connect, read)`` timeout and retry strategy), so
        authentication, time budgets and retries behave identically. Any
        construction failure falls back to the aiohttp transport rather than
        breaking async support.
        """
        native_cls = _load_native_async_client_cls()
        if native_cls is None:
            return None
        kwargs: Dict[str, Any] = {}
        if self.retry_strategy is not None:
            kwargs["retry_strategy"] = self.retry_strategy
        try:
            return native_cls(
                dict(self.config),
                signer=self.signer,
                service_endpoint=self.service_endpoint,
                skip_deserialization=True,
                timeout=self.timeout,
                **kwargs,
            )
        except Exception as e:
            logger.debug(
                "Falling back to built-in async transport; native "
                "AsyncGenerativeAiInferenceClient construction failed: %s",
                e,
            )
            return None

    async def _native_call(
        self,
        op: Callable[[Dict[str, Any]], Awaitable[Any]],
        details: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Run a non-streaming native operation, translating errors.

        Returns the raw response dict (``skip_deserialization=True`` keeps
        the SDK from turning it into model objects).
        """
        try:
            response = await op(details)
        except ServiceError as e:
            raise OCIAsyncRequestError(e.status, _service_error_body(e)) from e
        data: Dict[str, Any] = response.data
        return data

    async def _native_stream(
        self,
        resource_path: str,
        body: Dict[str, Any],
        operation_name: str,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream SSE events through the native client, translating errors.

        The SDK's generated operations are non-streaming; SSE is exposed on
        ``AsyncBaseClient.call_api_stream``, which yields parsed event dicts
        (the same shape ``_parse_sse_async`` yields on the fallback path).
        The retry strategy is resolved the way the generated operations do
        it (operation > client > ``DEFAULT_RETRY_STRATEGY``) so establishing
        a stream retries exactly like the sync client's streaming calls.
        """
        native = self._native_client()
        assert native is not None
        base = native.async_base_client
        stream = base.call_api_stream(
            resource_path=resource_path,
            method="POST",
            body=body,
            operation_name=operation_name,
            retry_strategy=self._stream_retry_strategy(base),
        )
        try:
            async for event in stream:
                yield event
        except ServiceError as e:
            raise OCIAsyncRequestError(e.status, _service_error_body(e)) from e

    @staticmethod
    def _stream_retry_strategy(base: Any) -> Any:
        """Mirror the generated operations' retry-strategy resolution."""
        from oci import retry

        client_strategy = getattr(base, "retry_strategy", None)
        preferred = getattr(base, "get_preferred_retry_strategy", None)
        strategy = (
            preferred(
                operation_retry_strategy=None, client_retry_strategy=client_strategy
            )
            if callable(preferred)
            else client_strategy
        )
        return strategy if strategy is not None else retry.DEFAULT_RETRY_STRATEGY

    def _fallback_timeout(self, timeout: Optional[Seconds]) -> aiohttp.ClientTimeout:
        """Timeout for one request on the aiohttp transport.

        Maps the ``(connect, read)`` pair the way the SDK's native async
        client does: the connect limit bounds establishing the connection
        and the read limit bounds each wait for data. There is no limit on
        the whole request, so a stream that keeps delivering chunks can run
        longer than the read timeout. A per-call ``timeout`` replaces the
        read limit.
        """
        connect, read = self.timeout
        if timeout is not None:
            read = timeout
        return aiohttp.ClientTimeout(
            total=None, connect=connect, sock_connect=connect, sock_read=read
        )

    def _ensure_signer(self) -> None:
        """Ensure we have a signer for request signing."""
        if self.signer is not None:
            return

        # For API_KEY auth, create signer from config using SDK's from_config
        if self.config:
            try:
                from oci.signer import Signer

                self.signer = Signer.from_config(self.config)
            except Exception as e:
                raise ValueError(f"Failed to create OCI signer from config: {e}") from e

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create a reusable aiohttp ClientSession.

        Reusing sessions improves performance via connection pooling
        and avoids repeated SSL handshake overhead.
        """
        if self._session is None or self._session.closed:
            ssl_context = ssl.create_default_context(cafile=certifi.where())
            connector = aiohttp.TCPConnector(ssl=ssl_context)
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def close(self) -> None:
        """Close the HTTP session and release resources.

        Safe to call more than once. The client stays usable afterwards:
        the native client is dropped here and rebuilt on the next call,
        mirroring how the fallback transport re-creates its aiohttp session.
        """
        if self._native is not None:
            native, self._native = self._native, None
            await native.close()
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    async def __aenter__(self) -> "OCIAsyncClient":
        """Enter async context manager."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit async context manager, closing the session."""
        await self.close()

    def _sign_headers(
        self,
        method: str,
        url: str,
        body: Optional[Dict[str, Any]] = None,
        stream: bool = False,
    ) -> Dict[str, str]:
        """Sign request headers using OCI signer.

        Args:
            method: HTTP method (POST, GET, etc.).
            url: Request URL.
            body: Request body as dictionary.
            stream: Whether this is a streaming request.

        Returns:
            Dictionary of signed headers.
        """
        # Create a requests.Request to sign
        req = requests.Request(method, url, json=body)
        prepared = req.prepare()

        # Sign the request
        signed = self.signer(prepared)

        # Extract signed headers
        headers = dict(signed.headers)

        # Add streaming headers if needed
        if stream:
            headers["Accept"] = "text/event-stream"

        return headers

    @asynccontextmanager
    async def _arequest(
        self,
        method: str,
        url: str,
        headers: Dict[str, str],
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[aiohttp.ClientTimeout] = None,
    ) -> AsyncGenerator[aiohttp.ClientResponse, None]:
        """Make an async HTTP request.

        Args:
            method: HTTP method.
            url: Request URL.
            headers: Request headers (should be signed).
            json_body: Request body as dictionary.
            timeout: aiohttp timeout for this request; defaults to the
                client's ``(connect, read)`` limits.

        Yields:
            aiohttp.ClientResponse object.
        """
        session = await self._get_session()
        client_timeout = (
            timeout if timeout is not None else self._fallback_timeout(None)
        )
        async with session.request(
            method,
            url,
            headers=headers,
            json=json_body,
            timeout=client_timeout,
        ) as response:
            yield response

    async def _parse_sse_async(
        self,
        content: aiohttp.StreamReader,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Parse Server-Sent Events from async stream.

        Args:
            content: aiohttp StreamReader object.

        Yields:
            Parsed JSON objects from SSE data lines.

        Note:
            Newlines within LLM response content don't affect parsing because:
            1. SSE uses double newline (\\n\\n) as event delimiter, not single \\n
            2. We only process lines starting with "data:" prefix
            3. Content is JSON-encoded, so literal newlines become escaped \\n
        """
        async for line in content:
            line = line.strip()
            if not line:
                continue

            decoded = line.decode("utf-8")

            # SSE format: "data: {...}"
            if decoded.lower().startswith("data:"):
                data = decoded[5:].strip()
                if data and not data.startswith("[DONE]"):
                    try:
                        yield json.loads(data)
                    except json.JSONDecodeError:
                        continue

    async def chat_async(
        self,
        compartment_id: str,
        chat_request_dict: Dict[str, Any],
        serving_mode_dict: Dict[str, Any],
        stream: bool = False,
        timeout: Optional[Seconds] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Make async chat request to OCI GenAI.

        Args:
            compartment_id: OCI compartment OCID.
            chat_request_dict: Chat request as dictionary.
            serving_mode_dict: Serving mode as dictionary.
            stream: Whether to stream the response.
            timeout: Fallback-transport read timeout in seconds; defaults to
                the client's resolved read timeout.

        Yields:
            For streaming: SSE event dictionaries.
            For non-streaming: Single response dictionary.
        """
        body = {
            "compartmentId": compartment_id,
            "servingMode": serving_mode_dict,
            "chatRequest": chat_request_dict,
        }

        native = self._native_client()
        if native is not None:
            if stream:
                async for event in self._native_stream("/actions/chat", body, "chat"):
                    yield event
            else:
                yield await self._native_call(native.chat, body)
            return

        url = f"{self.service_endpoint}/{OCI_GENAI_API_VERSION}/actions/chat"
        headers = self._sign_headers("POST", url, body, stream=stream)

        async with self._arequest(
            "POST", url, headers, body, self._fallback_timeout(timeout)
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OCIAsyncRequestError(response.status, error_text)

            if stream:
                async for event in self._parse_sse_async(response.content):
                    yield event
            else:
                data = await response.json()
                yield data

    async def embed_text_async(
        self,
        embed_text_details_dict: Dict[str, Any],
        timeout: Optional[Seconds] = None,
    ) -> Dict[str, Any]:
        """Make async embed-text request to OCI GenAI.

        Args:
            embed_text_details_dict: Serialized EmbedTextDetails (includes
                compartmentId, servingMode, inputs, ...), as produced by the
                SDK's ``sanitize_for_serialization``.
            timeout: Fallback-transport read timeout in seconds; defaults to
                the client's resolved read timeout.

        Returns:
            The embed-text response dictionary (``embeddings`` key holds the
            vectors).
        """
        native = self._native_client()
        if native is not None:
            return await self._native_call(native.embed_text, embed_text_details_dict)

        url = f"{self.service_endpoint}/{OCI_GENAI_API_VERSION}/actions/embedText"
        headers = self._sign_headers("POST", url, embed_text_details_dict)

        async with self._arequest(
            "POST",
            url,
            headers,
            embed_text_details_dict,
            self._fallback_timeout(timeout),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OCIAsyncRequestError(response.status, error_text)
            data: Dict[str, Any] = await response.json()
            return data

    async def rerank_text_async(
        self,
        rerank_text_details_dict: Dict[str, Any],
        timeout: Optional[Seconds] = None,
    ) -> Dict[str, Any]:
        """Make async rerank request to OCI GenAI.

        Args:
            rerank_text_details_dict: Serialized RerankTextDetails (includes
                compartmentId, servingMode, input, documents, ...), as
                produced by the SDK's ``sanitize_for_serialization``.
            timeout: Fallback-transport read timeout in seconds; defaults to
                the client's resolved read timeout.

        Returns:
            The rerank response dictionary (``documentRanks`` key holds the
            per-document scores).
        """
        native = self._native_client()
        if native is not None:
            return await self._native_call(native.rerank_text, rerank_text_details_dict)

        url = f"{self.service_endpoint}/{OCI_GENAI_API_VERSION}/actions/rerankText"
        headers = self._sign_headers("POST", url, rerank_text_details_dict)

        async with self._arequest(
            "POST",
            url,
            headers,
            rerank_text_details_dict,
            self._fallback_timeout(timeout),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OCIAsyncRequestError(response.status, error_text)
            data: Dict[str, Any] = await response.json()
            return data

    async def generate_text_async(
        self,
        generate_text_details_dict: Dict[str, Any],
        stream: bool = False,
        timeout: Optional[Seconds] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Make async generate-text (completion) request to OCI GenAI.

        Args:
            generate_text_details_dict: Serialized GenerateTextDetails
                (includes compartmentId, servingMode, inferenceRequest), as
                produced by the SDK's ``sanitize_for_serialization``.
            stream: Whether to stream the response.
            timeout: Fallback-transport read timeout in seconds; defaults to
                the client's resolved read timeout.

        Yields:
            For streaming: SSE event dictionaries.
            For non-streaming: a single response dictionary.
        """
        native = self._native_client()
        if native is not None:
            if stream:
                async for event in self._native_stream(
                    "/actions/generateText", generate_text_details_dict, "generate_text"
                ):
                    yield event
            else:
                yield await self._native_call(
                    native.generate_text, generate_text_details_dict
                )
            return

        url = f"{self.service_endpoint}/{OCI_GENAI_API_VERSION}/actions/generateText"
        headers = self._sign_headers(
            "POST", url, generate_text_details_dict, stream=stream
        )

        async with self._arequest(
            "POST",
            url,
            headers,
            generate_text_details_dict,
            self._fallback_timeout(timeout),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                raise OCIAsyncRequestError(response.status, error_text)

            if stream:
                async for event in self._parse_sse_async(response.content):
                    yield event
            else:
                data = await response.json()
                yield data
