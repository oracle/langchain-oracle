# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Unit tests for the ``timeout`` and ``max_retries`` client settings."""

from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import oci
import pytest
from oci.exceptions import ServiceError

from langchain_oci.chat_models import ChatOCIGenAI
from langchain_oci.common import async_support
from langchain_oci.common.async_support import (
    OCIAsyncClient,
    OCIAsyncRequestError,
    sync_client_retry_strategy,
)
from langchain_oci.common.auth import (
    _resolve_retry_strategy,
    create_oci_client_kwargs,
)


def _max_attempts(strategy: Any) -> Optional[int]:
    for checker in strategy.checkers.checkers:
        if hasattr(checker, "max_attempts"):
            return checker.max_attempts
    return None


def _client_kwargs(**kwargs: Any) -> Dict[str, Any]:
    with patch("oci.config.from_file", return_value={}):
        return create_oci_client_kwargs(auth_type="API_KEY", **kwargs)


class TestResolveRetryStrategy:
    def test_none_keeps_the_sdk_default(self) -> None:
        assert _resolve_retry_strategy(None) is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_zero_disables_retries(self) -> None:
        assert isinstance(_resolve_retry_strategy(0), oci.retry.NoneRetryStrategy)

    @pytest.mark.parametrize("max_retries", [1, 2, 5])
    def test_counts_retries_after_the_first_attempt(self, max_retries: int) -> None:
        strategy = _resolve_retry_strategy(max_retries)

        assert _max_attempts(strategy) == max_retries + 1

    def test_retries_the_same_errors_as_the_sdk_default(self) -> None:
        def service_checker(strategy: Any) -> Dict[str, Any]:
            return next(
                vars(checker)
                for checker in strategy.checkers.checkers
                if hasattr(checker, "service_error_retry_config")
            )

        assert service_checker(_resolve_retry_strategy(2)) == service_checker(
            oci.retry.DEFAULT_RETRY_STRATEGY
        )

    @pytest.mark.parametrize("max_retries", [-1, 1.5, "3", True])
    def test_rejects_invalid_values(self, max_retries: Any) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            _resolve_retry_strategy(max_retries)


class TestCreateClientKwargs:
    def test_defaults_are_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)

        kwargs = _client_kwargs()

        assert kwargs["timeout"] == (10, 240)
        assert kwargs["retry_strategy"] is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_timeout_and_max_retries_are_applied(self) -> None:
        kwargs = _client_kwargs(timeout=30, max_retries=2)

        assert kwargs["timeout"] == (10, 30)
        assert _max_attempts(kwargs["retry_strategy"]) == 3

    def test_connect_and_read_timeout_tuple(self) -> None:
        assert _client_kwargs(timeout=(5, 60))["timeout"] == (5, 60)

    @pytest.mark.parametrize(
        ("timeout", "expected"),
        [(0.5, (10, 0.5)), (2.5, (10, 2.5)), ((0.25, 1.5), (0.25, 1.5))],
    )
    def test_fractional_seconds_are_kept(self, timeout: Any, expected: Any) -> None:
        """urllib3 accepts a 0.5s read timeout; it must not become 0."""
        assert _client_kwargs(timeout=timeout)["timeout"] == expected

    def test_env_timeout_keeps_fractional_seconds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "0.5")
        assert _client_kwargs()["timeout"] == (10, 0.5)
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "90")
        assert _client_kwargs()["timeout"] == (10, 90)

    @pytest.mark.parametrize("timeout", [0, -1, 0.0, (0, 60), (10, -0.5), "30", True])
    def test_rejects_non_positive_and_non_numeric_timeouts(self, timeout: Any) -> None:
        with pytest.raises(ValueError, match="timeout"):
            _client_kwargs(timeout=timeout)

    def test_rejects_a_timeout_tuple_of_the_wrong_size(self) -> None:
        with pytest.raises(ValueError, match="connect_timeout, read_timeout"):
            _client_kwargs(timeout=(10, 20, 30))

    def test_rejects_a_non_numeric_env_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OCI_REQUEST_TIMEOUT", "soon")
        with pytest.raises(ValueError, match="OCI_REQUEST_TIMEOUT"):
            _client_kwargs()


class TestChatModelConstructor:
    def _build(self, **kwargs: Any) -> Dict[str, Any]:
        with patch("oci.config.from_file", return_value={}):
            with patch(
                "oci.generative_ai_inference.GenerativeAiInferenceClient"
            ) as client_cls:
                ChatOCIGenAI(
                    model_id="meta.llama-3.3-70b-instruct",
                    compartment_id="ocid1.compartment.oc1..example",
                    service_endpoint="https://inference.example.com",
                    **kwargs,
                )
        return dict(client_cls.call_args.kwargs)

    def test_passes_timeout_and_max_retries_to_the_client(self) -> None:
        client_kwargs = self._build(timeout=45, max_retries=1)

        assert client_kwargs["timeout"] == (10, 45)
        assert _max_attempts(client_kwargs["retry_strategy"]) == 2

    def test_subsecond_timeout_reaches_the_client(self) -> None:
        client_kwargs = self._build(timeout=0.5)

        assert client_kwargs["timeout"] == (10, 0.5)

    def test_zero_timeout_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            self._build(timeout=0)

    def test_max_retries_zero_disables_retries(self) -> None:
        client_kwargs = self._build(max_retries=0)

        assert isinstance(client_kwargs["retry_strategy"], oci.retry.NoneRetryStrategy)

    def test_unset_keeps_the_existing_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OCI_REQUEST_TIMEOUT", raising=False)

        client_kwargs = self._build()

        assert client_kwargs["timeout"] == (10, 240)
        assert client_kwargs["retry_strategy"] is oci.retry.DEFAULT_RETRY_STRATEGY

    def test_invalid_max_retries_is_reported(self) -> None:
        with pytest.raises(ValueError, match="max_retries"):
            self._build(max_retries=-1)

    def test_fields_are_accepted_with_an_injected_client(self) -> None:
        llm = ChatOCIGenAI(
            model_id="meta.llama-3.3-70b-instruct",
            client=MagicMock(),
            timeout=(5, 20),
            max_retries=3,
        )

        assert llm.timeout == (5, 20)
        assert llm.max_retries == 3


ENDPOINT = "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"


class TestSyncClientTimeout:
    """The async client takes the sync client's timeout when it is a real one."""

    @pytest.mark.parametrize("timeout", [30, 0.5, (5, 60), (0.25, 1.5)])
    def test_numbers_and_pairs_are_forwarded(self, timeout: Any) -> None:
        client = MagicMock()
        client.base_client.timeout = timeout

        assert async_support.sync_client_timeout(client) == timeout

    @pytest.mark.parametrize(
        "timeout", [MagicMock(), None, "30", (10,), (10, "60"), True, object()]
    )
    def test_anything_else_keeps_the_default(self, timeout: Any) -> None:
        client = MagicMock()
        client.base_client.timeout = timeout

        assert async_support.sync_client_timeout(client) is None

    def test_a_client_without_base_client_keeps_the_default(self) -> None:
        assert async_support.sync_client_timeout(object()) is None

    def test_the_chat_model_forwards_a_subsecond_timeout(self) -> None:
        client = MagicMock()
        client.base_client.timeout = (10, 0.5)
        llm = ChatOCIGenAI(
            model_id="meta.llama-3.3-70b-instruct",
            service_endpoint=ENDPOINT,
            client=client,
        )

        with patch.object(async_support, "_load_native_async_client_cls", lambda: None):
            assert llm._async_client.timeout == (10, 0.5)


def _throttled() -> ServiceError:
    return ServiceError(
        status=429, code="TooManyRequests", headers={}, message="slow down"
    )


class TestAsyncClientRetries:
    """``max_retries`` has to reach the async client, not only the sync one."""

    def test_sync_strategy_is_passed_to_the_native_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: Dict[str, Any] = {}

        class FakeNative:
            def __init__(self, config: Dict[str, Any], **kwargs: Any):
                built.update(kwargs)

        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: FakeNative
        )
        strategy = _resolve_retry_strategy(2)
        OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), retry_strategy=strategy
        )
        assert built["retry_strategy"] is strategy

        built.clear()
        OCIAsyncClient(service_endpoint=ENDPOINT, signer=MagicMock())
        assert "retry_strategy" not in built

    def test_only_sdk_strategies_are_taken_from_the_sync_client(self) -> None:
        strategy = _resolve_retry_strategy(0)
        assert sync_client_retry_strategy(MagicMock(retry_strategy=strategy)) is (
            strategy
        )
        # A mocked client's attribute is not a strategy the SDK can run.
        assert sync_client_retry_strategy(MagicMock()) is None
        assert sync_client_retry_strategy(object()) is None

    @pytest.mark.parametrize("build", ["chat", "llm", "embeddings", "rerank"])
    def test_models_forward_the_sync_strategy(
        self, build: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from langchain_oci import OCIGenAI, OCIGenAIEmbeddings, OCIGenAIRerank

        built: Dict[str, Any] = {}

        class FakeNative:
            def __init__(self, config: Dict[str, Any], **kwargs: Any):
                built.update(kwargs)

        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: FakeNative
        )
        strategy = _resolve_retry_strategy(0)
        sync_client = MagicMock(retry_strategy=strategy)
        sync_client.base_client.config = {}
        sync_client.base_client.timeout = (5, 60)
        common: Dict[str, Any] = {
            "client": sync_client,
            "service_endpoint": ENDPOINT,
            "compartment_id": "ocid1.compartment.oc1..example",
        }
        model: Any
        if build == "chat":
            model = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", **common)
        elif build == "llm":
            model = OCIGenAI(model_id="cohere.command", **common)
        elif build == "embeddings":
            model = OCIGenAIEmbeddings(model_id="cohere.embed-v4.0", **common)
        else:
            model = OCIGenAIRerank(model_id="cohere.rerank-v3.5", **common)

        model._async_client

        assert built["retry_strategy"] is strategy
        assert built["timeout"] == (5, 60)

    @pytest.mark.parametrize(
        ("max_retries", "expected_requests"), [(0, 1), (2, 3), (None, 8)]
    )
    @pytest.mark.parametrize("stream", [False, True])
    async def test_request_count_on_a_retryable_429(
        self,
        max_retries: Optional[int],
        expected_requests: int,
        stream: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Counts the requests the real native client sends on a 429."""
        if async_support._load_native_async_client_cls() is None:
            pytest.skip("installed oci SDK has no native async client")
        monkeypatch.setattr("time.sleep", lambda seconds: None)

        client = OCIAsyncClient(
            service_endpoint=ENDPOINT,
            # A signer type the SDK accepts without a config file.
            signer=MagicMock(
                spec=oci.auth.signers.InstancePrincipalsSecurityTokenSigner
            ),
            config={"region": "us-chicago-1"},
            retry_strategy=_resolve_retry_strategy(max_retries),
        )
        assert client._native is not None, "native client was not constructed"
        requests_sent = 0

        async def send(self: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal requests_sent
            requests_sent += 1
            raise _throttled()

        # The SDK class uses __slots__, so the stub goes on the class.
        monkeypatch.setattr(
            type(client._native.async_base_client), "_call_with_circuit_breaker", send
        )

        with pytest.raises(OCIAsyncRequestError) as raised:
            async for _ in client.chat_async("c", {}, {}, stream=stream):
                pass
        await client.close()

        assert raised.value.status == 429
        assert requests_sent == expected_requests


class TestAsyncFallbackTimeout:
    """The aiohttp fallback keeps connect and read limits apart."""

    @pytest.fixture
    def client(self, monkeypatch: pytest.MonkeyPatch) -> OCIAsyncClient:
        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: None
        )
        return OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), timeout=(5, 60)
        )

    def test_tuple_maps_to_connect_and_socket_read_limits(
        self, client: OCIAsyncClient
    ) -> None:
        timeout = client._fallback_timeout(None)

        assert timeout.sock_connect == 5
        assert timeout.connect == 5
        assert timeout.sock_read == 60
        # No whole-request deadline: a stream that keeps delivering chunks
        # for longer than the read timeout must not be cut off.
        assert timeout.total is None

    def test_per_call_timeout_replaces_the_read_limit_only(
        self, client: OCIAsyncClient
    ) -> None:
        timeout = client._fallback_timeout(120)

        assert (timeout.sock_connect, timeout.sock_read) == (5, 120)
        assert timeout.total is None

    def test_fractional_seconds_are_kept(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            async_support, "_load_native_async_client_cls", lambda: None
        )
        client = OCIAsyncClient(
            service_endpoint=ENDPOINT, signer=MagicMock(), timeout=0.5
        )

        assert client.timeout == (10, 0.5)
        assert client._fallback_timeout(None).sock_read == 0.5
        assert client._fallback_timeout(0.25).sock_read == 0.25

    @pytest.mark.parametrize("stream", [False, True])
    async def test_request_is_sent_with_the_split_limits(
        self, stream: bool, client: OCIAsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: Dict[str, Any] = {}

        class FakeResponse:
            status = 200
            content = MagicMock()

            async def __aenter__(self) -> "FakeResponse":
                return self

            async def __aexit__(self, *exc: Any) -> None:
                return None

            async def json(self) -> Dict[str, Any]:
                return {"ok": True}

        class FakeSession:
            def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
                sent.update(kwargs)
                return FakeResponse()

        async def get_session() -> FakeSession:
            return FakeSession()

        async def no_events(content: Any) -> Any:
            return
            yield  # pragma: no cover

        monkeypatch.setattr(client, "_get_session", get_session)
        monkeypatch.setattr(client, "_parse_sse_async", no_events)
        monkeypatch.setattr(client, "_sign_headers", lambda *a, **k: {})

        async for _ in client.chat_async("c", {}, {}, stream=stream):
            pass

        timeout = sent["timeout"]
        assert (timeout.total, timeout.sock_connect, timeout.sock_read) == (None, 5, 60)
