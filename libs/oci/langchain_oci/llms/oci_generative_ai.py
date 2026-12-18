# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

from __future__ import annotations

import json
import warnings
from abc import ABC, abstractmethod
from functools import cached_property
from typing import (
    Any,
    AsyncIterator,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models.llms import LLM
from langchain_core.outputs import GenerationChunk
from langchain_core.utils import pre_init
from pydantic import BaseModel, ConfigDict, Field

from langchain_oci.common.async_support import (
    OCIAsyncClient,
    sync_client_retry_strategy,
    sync_client_timeout,
)
from langchain_oci.common.auth import create_oci_client_kwargs
from langchain_oci.common.utils import CUSTOM_ENDPOINT_PREFIX, is_sse_sentinel
from langchain_oci.llms.utils import enforce_stop_tokens


class Provider(ABC):
    @property
    @abstractmethod
    def stop_sequence_key(self) -> str: ...

    @abstractmethod
    def completion_response_to_text(self, response: Any) -> str: ...


class CohereProvider(Provider):
    stop_sequence_key: str = "stop_sequences"

    def __init__(self) -> None:
        from oci.generative_ai_inference import models

        self.llm_inference_request = models.CohereLlmInferenceRequest

    def completion_response_to_text(self, response: Any) -> str:
        return response.data.inference_response.generated_texts[0].text


class GenericProvider(Provider):
    """Provider for models using generic API spec."""

    stop_sequence_key: str = "stop"

    def __init__(self) -> None:
        from oci.generative_ai_inference import models

        self.llm_inference_request = models.LlamaLlmInferenceRequest

    def completion_response_to_text(self, response: Any) -> str:
        return response.data.inference_response.choices[0].text


class MetaProvider(GenericProvider):
    """Provider for Meta models. This provider is for backward compatibility."""

    pass


class OCIGenAIBase(BaseModel, ABC):
    """Base class for OCI GenAI models"""

    client: Any = Field(default=None, exclude=True)  #: :meta private:

    auth_type: Optional[str] = "API_KEY"
    """Authentication type, could be

    API_KEY,
    SECURITY_TOKEN,
    INSTANCE_PRINCIPAL,
    RESOURCE_PRINCIPAL

    If not specified, API_KEY will be used
    """

    auth_profile: Optional[str] = "DEFAULT"
    """The name of the profile in ~/.oci/config
    If not specified , DEFAULT will be used
    """

    auth_file_location: Optional[str] = "~/.oci/config"
    """Path to the config file.
    If not specified, ~/.oci/config will be used
    """

    model_id: Optional[str] = None
    """Id of the model to call, e.g., cohere.command"""

    provider: Optional[str] = None
    """Provider name of the model. Default to None,
    will try to be derived from the model_id
    otherwise, requires user input
    """

    model_kwargs: Optional[Dict] = None
    """Keyword arguments to pass to the model"""

    service_endpoint: Optional[str] = None
    """service endpoint url"""

    compartment_id: Optional[str] = None
    """OCID of compartment"""

    is_stream: bool = False
    """Whether to stream back partial progress"""

    timeout: Optional[
        Union[int, float, Tuple[Union[int, float], Union[int, float]]]
    ] = None
    """Request timeout in seconds: a read timeout, or a
    ``(connect_timeout, read_timeout)`` tuple. Fractions of a second are kept
    (``0.5`` is half a second). Defaults to ``(10, 240)``, or to the
    ``OCI_REQUEST_TIMEOUT`` environment variable when it is set.
    Ignored when ``client`` is passed."""

    max_retries: Optional[int] = None
    """Maximum number of retries after the first attempt. ``None`` keeps the
    OCI SDK default retry strategy (up to 8 attempts); ``0`` disables retries.
    Applies to sync and async calls. Ignored when ``client`` is passed.

    This covers the OCI SDK's retries of the same request after a transient
    failure (throttling, 5xx, connection errors). It does not cover the
    parameter-compatibility resend: when a model rejects a parameter with a
    fixable HTTP 400, the request is corrected and sent again, at most twice,
    whatever ``max_retries`` is."""

    max_sequential_tool_calls: int = 8
    """Maximum tool calls before forcing final answer.
    Prevents infinite loops while allowing multi-step orchestration."""

    tool_result_guidance: bool = False
    """When True, injects a system message after tool results to guide
    models (especially Meta Llama) to incorporate tool results into
    their response as natural language instead of raw JSON."""

    model_config = ConfigDict(
        extra="forbid", arbitrary_types_allowed=True, protected_namespaces=()
    )

    @pre_init
    def validate_environment(cls, values: Dict) -> Dict:
        """Validate that OCI config and python package exists in environment."""

        # Skip creating new client if passed in constructor
        if values.get("client") is not None:
            return values

        try:
            import oci

            client_kwargs = create_oci_client_kwargs(
                auth_type=values["auth_type"],
                service_endpoint=values["service_endpoint"],
                auth_file_location=values["auth_file_location"],
                auth_profile=values["auth_profile"],
                timeout=values.get("timeout"),
                max_retries=values.get("max_retries"),
            )

            values["client"] = oci.generative_ai_inference.GenerativeAiInferenceClient(
                **client_kwargs
            )

        except ImportError as ex:
            raise ModuleNotFoundError(
                "Could not import oci python package. "
                "Please make sure you have the oci package installed."
            ) from ex
        except Exception as e:
            raise ValueError(
                """Could not authenticate with OCI client.
                Please check if ~/.oci/config exists.
                If INSTANCE_PRINCIPAL or RESOURCE_PRINCIPAL is used,
                please check the specified auth_profile, auth_file_location
                and auth_type are valid.""",
                e,
            ) from e

        return values

    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """Get the identifying parameters."""
        _model_kwargs = self.model_kwargs or {}
        return {
            **{"model_kwargs": _model_kwargs},
        }

    def _get_provider(self, provider_map: Mapping[str, Any]) -> Any:
        if self.provider is not None:
            provider = self.provider
        elif self.model_id is None:
            raise ValueError(
                "model_id is required to derive the provider, "
                "please provide the provider explicitly or specify "
                "the model_id to derive the provider."
            )
        elif self.model_id.startswith(CUSTOM_ENDPOINT_PREFIX):
            warnings.warn(
                f"Using 'generic' provider for custom endpoint {self.model_id}. "
                "If this is a Cohere model, explicitly set provider='cohere'.",
                UserWarning,
                stacklevel=2,
            )
            provider = "generic"
        else:
            provider = self.model_id.split(".")[0].lower()
            # Use generic provider for non-custom endpoint
            # if provider derived from the model_id is not in the provider map
            if provider not in provider_map:
                provider = "generic"

        if provider not in provider_map:
            raise ValueError(f"Invalid provider {provider}.")
        return provider_map[provider]


class OCIGenAI(LLM, OCIGenAIBase):
    """OCI large language models.

    To authenticate, the OCI client uses the methods described in
    https://docs.oracle.com/en-us/iaas/Content/API/Concepts/sdk_authentication_methods.htm

    The authentifcation method is passed through auth_type and should be one of:
    API_KEY (default), SECURITY_TOKEN, INSTANCE_PRINCIPAL, RESOURCE_PRINCIPAL

    Make sure you have the required policies (profile/roles) to
    access the OCI Generative AI service.
    If a specific config profile is used, you must pass
    the name of the profile (from ~/.oci/config) through auth_profile.
    If a specific config file location is used, you must pass
    the file location where profile name configs present
    through auth_file_location

    To use, you must provide the compartment id
    along with the endpoint url, and model id
    as named parameters to the constructor.

    Example:
        .. code-block:: python

            from langchain_oci.llms import OCIGenAI

            llm = OCIGenAI(
                model_id="MY_MODEL_ID",
                service_endpoint="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
                compartment_id="MY_OCID",
            )
    """

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    @property
    def _llm_type(self) -> str:
        """Return type of llm."""
        return "oci_generative_ai_completion"

    @property
    def _provider_map(self) -> Mapping[str, Any]:
        """Get the provider map"""
        return {
            "cohere": CohereProvider(),
            "meta": MetaProvider(),
            "generic": GenericProvider(),
        }

    @property
    def _provider(self) -> Any:
        """Get the internal provider object"""
        return self._get_provider(provider_map=self._provider_map)

    def _prepare_invocation_object(
        self, prompt: str, stop: Optional[List[str]], kwargs: Dict[str, Any]
    ) -> Dict[str, Any]:
        from oci.generative_ai_inference import models

        _model_kwargs = self.model_kwargs or {}
        if stop is not None:
            _model_kwargs[self._provider.stop_sequence_key] = stop

        if self.model_id is None:
            raise ValueError(
                "model_id is required to call the model, please provide the model_id."
            )

        if self.model_id.startswith(CUSTOM_ENDPOINT_PREFIX):
            serving_mode = models.DedicatedServingMode(endpoint_id=self.model_id)
        else:
            serving_mode = models.OnDemandServingMode(model_id=self.model_id)

        inference_params = {**_model_kwargs, **kwargs}
        inference_params["prompt"] = prompt
        inference_params["is_stream"] = self.is_stream

        invocation_obj = models.GenerateTextDetails(
            compartment_id=self.compartment_id,
            serving_mode=serving_mode,
            inference_request=self._provider.llm_inference_request(**inference_params),
        )

        return invocation_obj

    def _process_response(self, response: Any, stop: Optional[List[str]]) -> str:
        text = self._provider.completion_response_to_text(response)

        if stop is not None:
            text = enforce_stop_tokens(text, stop)

        return text

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Call out to OCIGenAI generate endpoint.

        Args:
            prompt: The prompt to pass into the model.
            stop: Optional list of stop words to use when generating.

        Returns:
            The string generated by the model.

        Example:
            .. code-block:: python

               response = llm.invoke("Tell me a joke.")
        """
        if self.is_stream:
            text = ""
            for chunk in self._stream(prompt, stop, run_manager, **kwargs):
                text += chunk.text
            if stop is not None:
                text = enforce_stop_tokens(text, stop)
            return text

        invocation_obj = self._prepare_invocation_object(prompt, stop, kwargs)
        response = self.client.generate_text(invocation_obj)
        return self._process_response(response, stop)

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[GenerationChunk]:
        """Stream OCIGenAI LLM on given prompt.

        Args:
            prompt: The prompt to pass into the model.
            stop: Optional list of stop words to use when generating.

        Returns:
            An iterator of GenerationChunks.

        Example:
            .. code-block:: python

            response = llm.stream("Tell me a joke.")
        """

        self.is_stream = True
        invocation_obj = self._prepare_invocation_object(prompt, stop, kwargs)
        response = self.client.generate_text(invocation_obj)

        for event in response.data.events():
            # Skip the non-JSON ``data: [DONE]`` terminal frame / empty frames
            # instead of raising JSONDecodeError (same guard as ChatOCIGenAI).
            if is_sse_sentinel(event.data):
                continue
            json_load = json.loads(event.data)
            if "text" in json_load:
                event_data_text = json_load["text"]
            else:
                event_data_text = ""
            chunk = GenerationChunk(text=event_data_text)
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    @cached_property
    def _async_client(self) -> OCIAsyncClient:
        """Get the async client, creating it on first access.

        Reuses the sync client's signer/config so sync and async requests
        authenticate identically (same pattern as ChatOCIGenAI's async mixin).
        """
        base_client = self.client.base_client
        return OCIAsyncClient(
            service_endpoint=self.service_endpoint,  # type: ignore[arg-type]
            signer=base_client.signer,
            config=getattr(base_client, "config", {}),
            timeout=sync_client_timeout(self.client),
            retry_strategy=sync_client_retry_strategy(self.client),
        )

    async def aclose(self) -> None:
        """Close the async HTTP client and release resources."""
        if "_async_client" in self.__dict__:
            await self._async_client.close()
            del self.__dict__["_async_client"]

    def _prepare_async_invocation_body(
        self, prompt: str, stop: Optional[List[str]], stream: bool, kwargs: Dict
    ) -> Dict[str, Any]:
        """Serialize a GenerateTextDetails for the async REST call.

        Unlike the sync path, the stream flag is passed explicitly instead of
        read from (or written to) the shared ``self.is_stream`` attribute, so
        concurrent async calls can't interfere with each other.
        """
        # _prepare_invocation_object is annotated as Dict but actually returns
        # the SDK's GenerateTextDetails object; treat it as Any here.
        invocation_obj: Any = self._prepare_invocation_object(prompt, stop, kwargs)
        invocation_obj.inference_request.is_stream = stream
        body: Dict[str, Any] = self.client.base_client.sanitize_for_serialization(
            invocation_obj
        )
        return body

    @staticmethod
    def _completion_text_from_dict(data: Dict[str, Any]) -> str:
        """Extract generated text from a raw generate-text REST response.

        Handles both response shapes: Cohere (``generatedTexts``) and
        Meta/generic (``choices``).
        """
        inference = data.get("inferenceResponse") or {}
        if inference.get("generatedTexts"):
            return str(inference["generatedTexts"][0].get("text", ""))
        if inference.get("choices"):
            return str(inference["choices"][0].get("text", ""))
        return ""

    async def _acall(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Async call to the OCIGenAI generate endpoint (native async I/O).

        Example:
            .. code-block:: python

               response = await llm.ainvoke("Tell me a joke.")
        """
        if self.is_stream:
            text = ""
            async for chunk in self._astream(prompt, stop, run_manager, **kwargs):
                text += chunk.text
            if stop is not None:
                text = enforce_stop_tokens(text, stop)
            return text

        body = self._prepare_async_invocation_body(prompt, stop, False, kwargs)
        response_data: Dict[str, Any] = {}
        async for data in self._async_client.generate_text_async(body):
            response_data = data

        text = self._completion_text_from_dict(response_data)
        if stop is not None:
            text = enforce_stop_tokens(text, stop)
        return text

    async def _astream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> AsyncIterator[GenerationChunk]:
        """Stream OCIGenAI LLM asynchronously (native async I/O).

        Example:
            .. code-block:: python

            async for chunk in llm.astream("Tell me a joke."):
                print(chunk.text, end="", flush=True)
        """
        body = self._prepare_async_invocation_body(prompt, stop, True, kwargs)
        async for event in self._async_client.generate_text_async(body, stream=True):
            chunk = GenerationChunk(text=event.get("text", ""))
            if run_manager:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
