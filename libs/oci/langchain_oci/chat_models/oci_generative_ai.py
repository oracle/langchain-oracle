# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""OCI Generative AI Chat Models."""

import importlib
import json
from operator import itemgetter
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Type,
    Union,
)

import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import (
    BaseChatModel,
    LangSmithParams,
    generate_from_stream,
)
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
)
from langchain_core.output_parsers import (
    JsonOutputParser,
    PydanticOutputParser,
)
from langchain_core.output_parsers.base import OutputParserLike
from langchain_core.output_parsers.openai_tools import (
    JsonOutputKeyToolsParser,
    PydanticToolsParser,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_json_schema
from langchain_openai import ChatOpenAI
from oci.exceptions import ServiceError
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient
from pydantic import BaseModel, ConfigDict, SecretStr, model_validator

from langchain_oci.chat_models.async_mixin import ChatOCIGenAIAsyncMixin
from langchain_oci.chat_models.providers import (
    CohereProvider,
    GeminiProvider,
    GenericProvider,
    MetaProvider,
    OpenAIProvider,
    Provider,
)
from langchain_oci.common.param_compat import (
    PARAM_RETRY_ATTEMPTS,
    adjust_request_for_param_error,
)
from langchain_oci.common.utils import (
    CUSTOM_ENDPOINT_PREFIX,
    OCIUtils,
    is_sse_sentinel,
)
from langchain_oci.llms.oci_generative_ai import OCIGenAIBase
from langchain_oci.llms.utils import enforce_stop_tokens

API_KEY = "<NOTUSED>"
COMPARTMENT_ID_HEADER = "opc-compartment-id"
CONVERSATION_STORE_ID_HEADER = "opc-conversation-store-id"
OUTPUT_VERSION = "responses/v1"
# httpx advertises zstd whenever `zstandard` is importable (langsmith pulls it
# in), and OCI's OpenAI endpoints then compress the response with zstd. httpx
# 0.28's zstd decoder can't handle those bodies and fails with "cannot use a
# decompressobj multiple times", so we ask for gzip/deflate only.
ACCEPT_ENCODING = "gzip, deflate"


def _build_headers(
    compartment_id: str,
    conversation_store_id: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, str]:
    """Build headers for the OCI OpenAI Responses API transport.

    The Responses API path stores conversation state server-side when
    ``store=True`` (the default), so a conversation-store OCID is required.
    For the Chat Completions transport (``use_responses_api=False``), use
    :func:`_build_chat_completions_headers` instead — that path has no
    server-side state and no conversation store.
    """
    store = kwargs.get("store", True)

    headers = {COMPARTMENT_ID_HEADER: compartment_id}

    if store:
        if conversation_store_id is None:
            raise ValueError(
                "Conversation Store Id must be provided when store is set to True"
            )
        headers[CONVERSATION_STORE_ID_HEADER] = conversation_store_id

    return headers


def _build_chat_completions_headers(compartment_id: str) -> Dict[str, str]:
    """Build headers for the OCI OpenAI Chat Completions transport.

    Chat Completions (``/openai/v1/chat/completions``) is stateless on OCI's
    side, so only the compartment header is required. Conversation-store
    and ``output_version`` are Responses-API-only concepts and must not be
    sent on this path.
    """
    return {COMPARTMENT_ID_HEADER: compartment_id}


class ChatOCIGenAI(ChatOCIGenAIAsyncMixin, BaseChatModel, OCIGenAIBase):
    """ChatOCIGenAI chat model integration.

    Setup:
      Install ``langchain-oci`` and the ``oci`` sdk.

      .. code-block:: bash

          pip install -U langchain-oci oci

    Key init args - completion params:
        model_id: str
            Id of the OCIGenAI chat model to use, e.g., cohere.command-r-16k.
        is_stream: bool
            Whether to stream back partial progress
        stream_usage: bool
            Whether streamed responses report token usage in the final chunk's
            ``usage_metadata`` (default True), matching non-streaming calls.
        model_kwargs: Optional[Dict]
            Keyword arguments to pass to the specific model used, e.g., temperature, max_tokens.

    Key init args - client params:
        service_endpoint: str
            The endpoint URL for the OCIGenAI service, e.g., https://inference.generativeai.us-chicago-1.oci.oraclecloud.com.
        compartment_id: str
            The compartment OCID.
        auth_type: str
            The authentication type to use, e.g., API_KEY (default), SECURITY_TOKEN, INSTANCE_PRINCIPAL, RESOURCE_PRINCIPAL.
        auth_profile: Optional[str]
            The name of the profile in ~/.oci/config, if not specified , DEFAULT will be used.
        auth_file_location: Optional[str]
            Path to the config file, If not specified, ~/.oci/config will be used.
        provider: str
            Provider name of the model. Default to None, will try to be derived from the model_id otherwise, requires user input.
    See full list of supported init args and their descriptions in the params section.

    Instantiate:
        .. code-block:: python

            from langchain_oci.chat_models import ChatOCIGenAI

            chat = ChatOCIGenAI(
                model_id="cohere.command-r-16k",
                service_endpoint="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
                compartment_id="MY_OCID",
                model_kwargs={"temperature": 0.7, "max_tokens": 500},
            )

    Invoke:
        .. code-block:: python
            messages = [
                SystemMessage(content="your are an AI assistant."),
                AIMessage(content="Hi there human!"),
                HumanMessage(content="tell me a joke."),
            ]
            response = chat.invoke(messages)

    Stream:
        .. code-block:: python

        for r in chat.stream(messages):
            print(r.content, end="", flush=True)

    Response metadata
        .. code-block:: python

        response = chat.invoke(messages)
        print(response.response_metadata)

    """  # noqa: E501

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
    )

    use_responses_api: bool = False
    """Whether to use the Responses API instead of the Chat API."""

    stream_usage: bool = True
    """Whether streamed responses report token usage.

    When True, streaming requests set ``stream_options.is_include_usage`` so
    OCI returns the token counts, which land in ``usage_metadata`` on the
    final streamed chunk; the merged message then matches what ``invoke``
    returns. A ``stream_options`` passed via ``model_kwargs`` takes
    precedence. Set to False to send streaming requests exactly as before.
    """

    temperature: Optional[float] = None
    """Sampling temperature. Takes precedence over model_kwargs["temperature"]."""

    max_tokens: Optional[int] = None
    """Maximum number of tokens to generate.
    Takes precedence over model_kwargs["max_tokens"]."""

    stop: Optional[List[str]] = None
    """Default stop sequences, used when a call doesn't pass its own."""

    # Cached provider instance (not a Pydantic field to avoid serialization)
    _cached_provider_instance: Optional[Provider] = None

    @model_validator(mode="before")
    @classmethod
    def _map_streaming_alias(cls, values: Any) -> Any:
        """Accept the standard ``streaming`` kwarg as an alias for ``is_stream``.

        ``streaming`` is intentionally NOT a pydantic field: the ``@pre_init``
        validator on OCIGenAIBase marks every field as explicitly set, and
        langchain-core's ``_streaming_disabled`` hard-disables streaming when
        a ``streaming`` field is "set" to False -- which would silently turn
        every ``.stream()`` call into a non-streaming ``.invoke()``.
        """
        if isinstance(values, dict) and "streaming" in values:
            values = dict(values)
            values["is_stream"] = values.pop("streaming")
        return values

    @property
    def streaming(self) -> bool:
        """Standard-parameter alias for ``is_stream``."""
        return self.is_stream

    @property
    def _llm_type(self) -> str:
        """Return the type of the language model."""
        return "oci_generative_ai_chat"

    def _get_ls_params(
        self, stop: Optional[List[str]] = None, **kwargs: Any
    ) -> LangSmithParams:
        """Get standard params for tracing."""
        ls_params = super()._get_ls_params(stop=stop, **kwargs)
        ls_params["ls_provider"] = "oci"
        model_name = kwargs.get("model") or self.model_id
        if model_name:
            ls_params["ls_model_name"] = model_name
        _model_kwargs = self.model_kwargs or {}
        temperature = (
            self.temperature
            if self.temperature is not None
            else _model_kwargs.get("temperature")
        )
        if temperature is not None:
            ls_params["ls_temperature"] = temperature
        max_tokens = (
            self.max_tokens
            if self.max_tokens is not None
            else _model_kwargs.get("max_tokens")
        )
        if max_tokens is not None:
            ls_params["ls_max_tokens"] = max_tokens
        ls_stop = stop if stop is not None else self.stop
        if ls_stop:
            ls_params["ls_stop"] = ls_stop
        return ls_params

    @property
    def _provider_map(self) -> Mapping[str, Provider]:
        """Mapping from provider name to provider instance."""
        return {
            "cohere": CohereProvider(),
            "google": GeminiProvider(),
            "meta": MetaProvider(),
            "openai": OpenAIProvider(),
            "generic": GenericProvider(),
        }

    @property
    def _provider(self) -> Any:
        """Get the internal provider object (cached for stateful providers)."""
        if self._cached_provider_instance is None:
            if self.use_responses_api:
                self._cached_provider_instance = GenericProvider()
            else:
                self._cached_provider_instance = self._get_provider(
                    provider_map=self._provider_map
                )
        return self._cached_provider_instance

    def _normalize_response_format(self, response_format: Any) -> Any:
        """Convert an OpenAI-shaped ``response_format`` dict to the OCI form.

        LangChain agents (``create_agent`` with a provider strategy) and code
        written against OpenAI-compatible models pass
        ``{"type": "json_schema", "json_schema": {"name", "schema", "strict"}}``
        or ``{"type": "json_object"}``. The service rejects those as sent, so
        they are converted to what ``with_structured_output`` builds. Anything
        else, including OCI model objects and OCI-shaped dicts, is returned
        unchanged.
        """
        if not isinstance(response_format, dict):
            return response_format

        format_type = response_format.get("type")
        if format_type == "json_object":
            return {"type": "JSON_OBJECT"}
        if format_type != "json_schema":
            return response_format

        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or not isinstance(
            json_schema.get("schema"), dict
        ):
            raise ValueError(
                "response_format of type 'json_schema' needs a 'json_schema' "
                "object with a 'schema', for example "
                "{'type': 'json_schema', 'json_schema': {'name': 'Answer', "
                "'schema': {...}}}."
            )

        # OCI doesn't support $ref and $defs, so they are inlined. A recursive
        # reference cannot be inlined without dropping the constraints below
        # it, and the model could then return output the caller's schema
        # rejects, so refuse it instead of sending a weaker schema.
        recursive_ref = OCIUtils.find_recursive_schema_ref(json_schema["schema"])
        if recursive_ref is not None:
            raise ValueError(
                "response_format of type 'json_schema' has a recursive "
                f"reference to '{recursive_ref}'. OCI Generative AI does not "
                "support '$ref', and a recursive schema cannot be inlined "
                "without losing its constraints. Use a schema with a fixed "
                "nesting depth."
            )
        schema = OCIUtils.resolve_schema_refs(json_schema["schema"])
        response_json_schema = self._provider.oci_response_json_schema(
            name=json_schema.get("name") or schema.get("title", "response"),
            description=json_schema.get("description") or schema.get("description", ""),
            schema=schema,
            is_strict=bool(json_schema.get("strict", False)),
        )
        return self._provider.oci_json_schema_response_format(
            json_schema=response_json_schema
        )

    def _prepare_request(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        stream: bool,
        **kwargs: Any,
    ) -> Any:
        """
        Prepare the OCI chat request from LangChain messages.

        This method consolidates model kwargs, stop tokens, and message history.
        """
        try:
            from oci.generative_ai_inference import models

        except ImportError as ex:
            raise ModuleNotFoundError(
                "Could not import oci python package. "
                "Please make sure you have the oci package installed."
            ) from ex

        if "tool_choice" in kwargs:
            processed_tool_choice = self._provider.process_tool_choice(
                kwargs.pop("tool_choice")
            )
            if processed_tool_choice is not None:
                kwargs["tool_choice"] = processed_tool_choice

        oci_params = self._provider.messages_to_oci_params(
            messages,
            max_sequential_tool_calls=self.max_sequential_tool_calls,
            tool_result_guidance=self.tool_result_guidance,
            model_id=self.model_id,
            **kwargs,
        )

        oci_params["is_stream"] = stream
        # Copy so per-request keys (e.g. stop sequences) never leak into the
        # shared self.model_kwargs dict.
        _model_kwargs = dict(self.model_kwargs or {})

        if self.temperature is not None:
            _model_kwargs["temperature"] = self.temperature
        if self.max_tokens is not None:
            _model_kwargs["max_tokens"] = self.max_tokens

        if stop is None:
            stop = self.stop
        if stop is not None:
            _model_kwargs[self._provider.stop_sequence_key] = stop

        chat_params = {**_model_kwargs, **kwargs, **oci_params}

        if chat_params.get("response_format") is not None:
            chat_params["response_format"] = self._normalize_response_format(
                chat_params["response_format"]
            )

        # Apply provider-specific parameter transformations
        # (e.g. OpenAIProvider maps max_tokens -> max_completion_tokens here)
        chat_params = self._provider.normalize_params(chat_params)

        if not self.model_id:
            raise ValueError("Model ID is required for chat.")
        if self.model_id.startswith(CUSTOM_ENDPOINT_PREFIX):
            serving_mode = models.DedicatedServingMode(endpoint_id=self.model_id)
        else:
            serving_mode = models.OnDemandServingMode(model_id=self.model_id)

        # Check if V2 API should be used (currently for Cohere vision models)
        # This flag is set by the provider's messages_to_oci_params() method when it
        # detects multimodal content. The V2 API check is kept at this level (rather
        # than within the provider) to maintain consistency across all providers and
        # allow future providers to use V2 APIs without modifying core logic.
        use_v2 = chat_params.pop("_use_v2_api", False)

        if use_v2:
            # Use V2 API: Supports multimodal content (text + images)
            # Currently used by Cohere Command A Vision for image analysis
            v2_request_class = getattr(self._provider, "oci_chat_request_v2", None)
            if v2_request_class is None:
                raise ValueError(
                    f"V2 API is not supported by the current provider "
                    f"({type(self._provider).__name__}). "
                    "V2 API with multimodal support is only available for "
                    "Cohere models."
                )
            chat_request = v2_request_class(**chat_params)
        else:
            # Use V1 API: Standard text-only chat requests
            # Used by all models that don't require multimodal capabilities
            chat_request = self._provider.oci_chat_request(**chat_params)

        # OCI reports token usage on a chat stream only when asked to via
        # stream_options.is_include_usage: GENERIC-format models then send one
        # usage-only event after the finish event, COHERE-format models put it
        # on the finish event (see Provider.chat_stream_usage). An explicit
        # stream_options from model_kwargs wins; the param-compat retry drops
        # the option if a model ever rejects it.
        if (
            stream
            and self.stream_usage
            and "stream_options" in getattr(chat_request, "swagger_types", {})
            and getattr(chat_request, "stream_options", None) is None
        ):
            chat_request.stream_options = models.StreamOptions(is_include_usage=True)

        request = models.ChatDetails(
            compartment_id=self.compartment_id,
            serving_mode=serving_mode,
            chat_request=chat_request,
        )

        return request

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], type, Callable, BaseTool]],
        *,
        tool_choice: Optional[
            Union[dict, str, Literal["auto", "none", "required", "any"], bool]
        ] = None,
        parallel_tool_calls: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tool-like objects to this chat model.

        Assumes model is compatible with Meta's tool-calling API.

        Args:
            tools: A list of tool definitions to bind to this chat model.
                Can be a dictionary, pydantic model, or callable. Pydantic
                models and callables will be automatically converted to
                their schema dictionary representation.
            tool_choice: Which tool to require the model to call. Options are:
                - str of the form "<<tool_name>>": calls <<tool_name>> tool.
                - "auto": automatically selects a tool (including no tool).
                - "none": does not call a tool.
                - "any" or "required" or True: force at least one tool to be called.
                - dict of the form
                    {"type": "function", "function": {"name": <<tool_name>>}}:
                calls <<tool_name>> tool.
                - False or None: no effect, default Meta behavior.
            parallel_tool_calls: Whether to enable parallel function calling.
                If True, the model can call multiple tools simultaneously.
                If False or None (default), tools are called sequentially.
                Supported for models using GenericChatRequest (Meta, xAI Grok,
                OpenAI, Mistral). Not supported for Cohere models.
            kwargs: Any additional parameters are passed directly to
                :meth:`~langchain_oci.chat_models.oci_generative_ai.ChatOCIGenAI.bind`.
        """

        formatted_tools = [self._provider.convert_to_oci_tool(tool) for tool in tools]

        if tool_choice is not None:
            # Stored raw and translated per-provider at request time
            # (_prepare_request), so binding stays declarative: providers
            # that reject tool_choice (e.g. Cohere) raise on invoke, not
            # on bind.
            kwargs["tool_choice"] = tool_choice

        # Add parallel tool calls support (only when explicitly enabled)
        if parallel_tool_calls:
            if not self._provider.supports_parallel_tool_calls:
                raise ValueError(
                    "Parallel tool calls not supported for this provider. "
                    "Only GenericChatRequest models support parallel tool calling."
                )
            kwargs["is_parallel_tool_calls"] = True

        return super().bind(tools=formatted_tools, **kwargs)  # type: ignore[return-value, unused-ignore]

    def with_structured_output(
        self,
        schema: Optional[Union[Dict, Type[BaseModel]]] = None,
        *,
        method: Literal[
            "function_calling", "json_schema", "json_mode"
        ] = "function_calling",
        include_raw: bool = False,
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Union[Dict, BaseModel]]:
        """Model wrapper that returns outputs formatted to match the given schema.

        Args:
            schema: The output schema as a dict or a Pydantic class. If a Pydantic class
                then the model output will be an object of that class. If a dict then
                the model output will be a dict. With a Pydantic class the returned
                attributes will be validated, whereas with a dict they will not be. If
                `method` is "function_calling" and `schema` is a dict, then the dict
                must match the OCI Generative AI function-calling spec.
            method:
                The method for steering model generation, either "function_calling" (default method)
                or "json_mode" or "json_schema". If "function_calling" then the schema
                will be converted to an OCI function and the returned model will make
                use of the function-calling API. If "json_mode" then Cohere's JSON mode will be
                used. Note that if using "json_mode" then you must include instructions
                for formatting the output into the desired schema into the model call.
                If "json_schema" then it allows the user to pass a json schema (or pydantic)
                to the model for structured output.
            include_raw:
                If False then only the parsed structured output is returned. If
                an error occurs during model output parsing it will be raised. If True
                then both the raw model response (a BaseMessage) and the parsed model
                response will be returned. If an error occurs during output parsing it
                will be caught and returned as well. The final output is always a dict
                with keys "raw", "parsed", and "parsing_error".
            strict:
                Whether to enforce strict schema adherence. Only honored by the
                "json_schema" method (mapped to the OCI response-format
                ``is_strict`` flag, default True); accepted and ignored by the
                other methods for cross-provider compatibility.

        Returns:
            A Runnable that takes any ChatModel input and returns as output:

                If include_raw is True then a dict with keys:
                    raw: BaseMessage
                    parsed: Optional[_DictOrPydantic]
                    parsing_error: Optional[BaseException]

                If include_raw is False then just _DictOrPydantic is returned,
                where _DictOrPydantic depends on the schema:

                If schema is a Pydantic class then _DictOrPydantic is the Pydantic
                    class.

                If schema is a dict then _DictOrPydantic is a dict.

        """  # noqa: E501
        if kwargs:
            raise ValueError(f"Unsupported arguments: {kwargs}")
        is_pydantic_schema = OCIUtils.is_pydantic_class(schema)

        # Structured-output metadata surfaced to tracing/callbacks
        # (consumed and popped by BaseChatModel before the request is built).
        try:
            ls_format_schema = (
                convert_to_json_schema(schema) if schema is not None else None
            )
        except ValueError:
            ls_format_schema = None
        ls_structured_output_format = {
            "kwargs": {"method": method, "strict": strict},
            "schema": ls_format_schema,
        }

        if method == "function_calling":
            if schema is None:
                raise ValueError("Schema must be provided for function_calling method.")
            # Force tool use when the provider supports tool_choice, so the
            # model returns structured output instead of free-form text.
            # Respect an explicit caller-supplied tool_choice to allow opting
            # out when a specific provider/model handles "required" poorly.
            bind_kwargs: Dict[str, Any] = {**kwargs}
            if self._provider.supports_tool_choice and "tool_choice" not in bind_kwargs:
                bind_kwargs["tool_choice"] = "required"
            bind_kwargs["ls_structured_output_format"] = ls_structured_output_format
            llm = self.bind_tools([schema], **bind_kwargs)
            tool_name = getattr(self._provider.convert_to_oci_tool(schema), "name")
            if is_pydantic_schema:
                output_parser: OutputParserLike = PydanticToolsParser(
                    tools=[schema],
                    first_tool_only=True,
                )
            else:
                output_parser = JsonOutputKeyToolsParser(
                    key_name=tool_name, first_tool_only=True
                )
        elif method == "json_mode":
            llm = self.bind(  # type: ignore[assignment, unused-ignore]
                response_format={"type": "JSON_OBJECT"},
                ls_structured_output_format=ls_structured_output_format,
            )
            output_parser = (
                PydanticOutputParser(pydantic_object=schema)
                if is_pydantic_schema
                else JsonOutputParser()
            )
        elif method == "json_schema":
            if is_pydantic_schema:
                # model_json_schema is pydantic v2; v1 models expose schema()
                schema_method = getattr(schema, "model_json_schema", None) or getattr(
                    schema, "schema"
                )
                json_schema_dict: Dict[str, Any] = schema_method()
            else:
                json_schema_dict = schema  # type: ignore[assignment]

            # Resolve $ref references as OCI doesn't support $ref and $defs
            json_schema_dict = OCIUtils.resolve_schema_refs(json_schema_dict)

            response_json_schema = self._provider.oci_response_json_schema(
                name=json_schema_dict.get("title", "response"),
                description=json_schema_dict.get("description", ""),
                schema=json_schema_dict,
                is_strict=strict if strict is not None else True,
            )

            response_format_obj = self._provider.oci_json_schema_response_format(
                json_schema=response_json_schema
            )

            llm = self.bind(  # type: ignore[assignment, unused-ignore]
                response_format=response_format_obj,
                ls_structured_output_format=ls_structured_output_format,
            )
            if is_pydantic_schema:
                output_parser = PydanticOutputParser(pydantic_object=schema)
            else:
                output_parser = JsonOutputParser()
        else:
            raise ValueError(
                f"Unrecognized method argument. "
                f"Expected `function_calling`, `json_schema` or `json_mode`."
                f"Received: `{method}`."
            )
        if include_raw:
            parser_assign = RunnablePassthrough.assign(
                parsed=itemgetter("raw") | output_parser, parsing_error=lambda _: None
            )
            parser_none = RunnablePassthrough.assign(parsed=lambda _: None)
            parser_with_fallback = parser_assign.with_fallbacks(
                [parser_none], exception_key="parsing_error"
            )
            return RunnableMap(raw=llm) | parser_with_fallback
        return llm | output_parser

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Call out to a OCIGenAI chat model.

        Args:
            messages: list of LangChain messages
            stop: Optional list of stop words to use.

        Returns:
            LangChain ChatResult

        Example:
            .. code-block:: python

               messages = [
                   HumanMessage(content="hello!"),
                   AIMessage(content="Hi there human!"),
                   HumanMessage(content="Meow!"),
               ]

               response = llm.invoke(messages)
        """
        if self.is_stream:
            stream_iter = self._stream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return generate_from_stream(stream_iter)

        request = self._prepare_request(messages, stop=stop, stream=False, **kwargs)
        if self.use_responses_api:
            response = self._call_responses_api(request, stream=False)
        else:
            response = self._chat_with_param_retry(request)

        content = self._provider.chat_response_to_text(response)

        if stop is not None:
            content = enforce_stop_tokens(content, stop)

        raw_tool_calls = self._provider.chat_tool_calls(response)

        generation_info = self._provider.chat_generation_info(response)
        # Standard response_metadata key expected by LangChain tooling
        # (traces, callbacks); model_id is kept for backwards compatibility.
        generation_info.setdefault("model_name", response.data.model_id)

        if raw_tool_calls:
            generation_info["tool_calls"] = self._provider.format_response_tool_calls(
                raw_tool_calls
            )

        llm_output = {
            "model_id": response.data.model_id,
            "model_version": response.data.model_version,
            "request_id": response.request_id,
            "content-length": response.headers["content-length"],
        }
        tool_calls = []
        if raw_tool_calls:
            tool_calls = [
                OCIUtils.convert_oci_tool_call_to_langchain(tool_call)
                for tool_call in raw_tool_calls
            ]

        # Create usage_metadata if usage information is available
        usage_metadata = None
        if hasattr(response.data.chat_response, "usage"):
            usage_metadata = OCIUtils.create_usage_metadata(
                response.data.chat_response.usage
            )

        message = AIMessage(
            content=content or "",
            additional_kwargs=generation_info,
            tool_calls=tool_calls,
            usage_metadata=usage_metadata,
        )
        return ChatResult(
            generations=[
                ChatGeneration(message=message, generation_info=generation_info)
            ],
            llm_output=llm_output,
        )

    def _chat_with_param_retry(self, request: Any) -> Any:
        """Call ``client.chat``, retrying after fixable 400 parameter errors.

        Some models reject parameters only at request time (e.g. legacy
        ``openai.gpt-5``: ``400 unsupported_value`` for non-default
        ``temperature``/``top_p``). Parse the structured error, drop or
        rename the rejected parameter on the request, and retry.
        """
        for attempt in range(PARAM_RETRY_ATTEMPTS):
            try:
                return self.client.chat(request)
            except ServiceError as e:
                if (
                    e.status != 400
                    or attempt == PARAM_RETRY_ATTEMPTS - 1
                    or not adjust_request_for_param_error(e, request.chat_request)
                ):
                    raise
        raise RuntimeError("unreachable")  # pragma: no cover

    def _get_oci_signer(self) -> Any:
        """Get or create the OCI request signer for HTTP REST requests."""
        signer = getattr(getattr(self, "client", None), "base_client", None)
        if signer is not None and hasattr(signer, "signer"):
            return signer.signer

        from langchain_oci.common.auth import create_oci_client_kwargs

        client_kwargs = create_oci_client_kwargs(
            auth_type=self.auth_type or "API_KEY",
            service_endpoint=self.service_endpoint,
            auth_file_location=self.auth_file_location or "~/.oci/config",
            auth_profile=self.auth_profile or "DEFAULT",
        )
        signer = client_kwargs.get("signer")
        if signer is None and client_kwargs.get("config"):
            import oci

            signer = oci.signer.Signer.from_config(client_kwargs["config"])
        return signer

    def _call_responses_api(self, request_details: Any, stream: bool = False) -> Any:
        """Call OCI Responses REST API endpoint (/v1/responses) directly via HTTP.

        Builds an OpenAI Responses-compatible payload:
        - ``input`` (not ``messages``)
        - ``max_output_tokens`` (not ``max_tokens``)
        - ``compartment_id`` / ``top_k`` stay out of the body; the compartment
          is conveyed only via the ``opc-compartment-id`` header.
        """
        import requests as _requests

        endpoint = (
            self.service_endpoint
            or "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com"
        ).rstrip("/")
        url = f"{endpoint}/v1/responses"

        headers = {
            "Content-Type": "application/json",
        }
        if self.compartment_id:
            headers["opc-compartment-id"] = self.compartment_id

        signer = self._get_oci_signer()

        chat_req = getattr(request_details, "chat_request", None)
        payload: Dict[str, Any] = {
            "model": self.model_id,
            "stream": stream,
        }

        if chat_req:
            # Build ``input`` (OpenAI Responses schema) from SDK messages.
            if hasattr(chat_req, "messages") and chat_req.messages:
                formatted_input: List[Dict[str, Any]] = []
                for msg in chat_req.messages:
                    role = str(getattr(msg, "role", "user")).lower()
                    content = getattr(msg, "content", "")
                    # Flatten content list / SDK objects to plain text.
                    if isinstance(content, list):
                        parts_text: List[str] = []
                        for part in content:
                            if isinstance(part, dict):
                                parts_text.append(part.get("text", ""))
                            elif isinstance(part, str):
                                parts_text.append(part)
                            else:
                                parts_text.append(getattr(part, "text", str(part)))
                        content = "".join(parts_text)
                    formatted_input.append({"role": role, "content": content})
                payload["input"] = formatted_input

            # Map max_tokens -> max_output_tokens; skip top_k / compartment_id.
            _param_map = {
                "max_tokens": "max_output_tokens",
                "temperature": "temperature",
                "top_p": "top_p",
                "frequency_penalty": "frequency_penalty",
                "presence_penalty": "presence_penalty",
            }
            for sdk_attr, api_key in _param_map.items():
                val = getattr(chat_req, sdk_attr, None)
                if val is not None:
                    payload[api_key] = val

        res = _requests.post(
            url,
            json=payload,
            headers=headers,
            auth=signer,
            stream=stream,
            timeout=240,
        )
        res.raise_for_status()

        if stream:
            return res
        else:
            return self._process_responses_api_response(res.json(), res.headers)

    @staticmethod
    def _extract_responses_api_text(data_dict: Dict[str, Any]) -> str:
        """Extract the assistant text from an OpenAI Responses API JSON body.

        The actual schema nests text at::

            output[].content[].text   (where content[].type == "output_text")
        """
        texts: List[str] = []
        for item in data_dict.get("output", []):
            if not isinstance(item, dict):
                continue
            for part in item.get("content", []):
                if (
                    isinstance(part, dict)
                    and part.get("type") == "output_text"
                    and "text" in part
                ):
                    texts.append(part["text"])
        return "".join(texts)

    def _process_responses_api_response(
        self, data_dict: Dict[str, Any], headers: Any
    ) -> Any:
        """Wrap REST API response JSON into an OCI-compatible response object.

        Uses ``types.SimpleNamespace`` instead of ``unittest.mock.MagicMock``
        so attribute access is explicit and missing fields raise
        ``AttributeError`` immediately (instead of silently returning new mocks).
        """
        from types import SimpleNamespace

        model_id = data_dict.get("model", self.model_id or "")
        model_version = data_dict.get("model_version", "1.0")

        # --- extract text from the Responses schema ---
        content_text = self._extract_responses_api_text(data_dict)

        # Build an object graph compatible with GenericProvider expectations:
        #   response.data.chat_response.choices[0].message.content[0].text
        #   response.data.chat_response.choices[0].message.tool_calls
        #   response.data.chat_response.choices[0].finish_reason
        part = SimpleNamespace(text=content_text)
        msg_obj = SimpleNamespace(
            content=[part],
            tool_calls=None,
            reasoning_content=None,
        )
        choice_obj = SimpleNamespace(
            message=msg_obj,
            finish_reason="stop",
        )

        # Usage: Responses API returns input_tokens / output_tokens.
        raw_usage = data_dict.get("usage", {})
        usage = SimpleNamespace(
            input_tokens=raw_usage.get("input_tokens", 0),
            output_tokens=raw_usage.get("output_tokens", 0),
            total_tokens=raw_usage.get(
                "total_tokens",
                raw_usage.get("input_tokens", 0) + raw_usage.get("output_tokens", 0),
            ),
        )

        chat_response = SimpleNamespace(
            choices=[choice_obj],
            usage=usage,
            time_created=None,
        )

        response_data = SimpleNamespace(
            model_id=model_id,
            model_version=model_version,
            chat_response=chat_response,
        )

        response_wrapper = SimpleNamespace(
            data=response_data,
            request_id=headers.get(
                "opc-request-id", headers.get("x-request-id", "req-1")
            ),
            headers={"content-length": str(headers.get("content-length", "0"))},
        )

        return response_wrapper

    def _stream_responses_api(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Stream via the OCI Responses REST API with SSE parsing.

        The Responses API emits Server-Sent Events with typed event names:
        - ``response.output_text.delta``  — incremental text tokens
        - ``response.completed``          — final event with full response
        - other lifecycle events are acknowledged but not surfaced as chunks.
        """
        request = self._prepare_request(messages, stop=stop, stream=True, **kwargs)
        raw_response = self._call_responses_api(request, stream=True)

        # The service sends ``text/event-stream`` without a charset, so
        # requests would fall back to ISO-8859-1 and garble multi-byte
        # UTF-8 characters. SSE is always UTF-8.
        raw_response.encoding = "utf-8"

        event_type: Optional[str] = None
        for raw_line in raw_response.iter_lines(decode_unicode=True):
            if not raw_line:
                # Blank line = end of SSE event frame; reset.
                event_type = None
                continue

            if raw_line.startswith("event:"):
                event_type = raw_line[len("event:") :].strip()
                continue

            if raw_line.startswith("data:"):
                data_str = raw_line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break

                try:
                    event_data = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # Extract event type from data JSON if present (or fallback
                # to event_type header line).
                current_event_type = event_data.get("type", event_type)

                if (
                    current_event_type == "response.output_text.delta"
                    or "delta" in event_data
                ):
                    delta = event_data.get("delta", "")
                    if delta:
                        chunk = ChatGenerationChunk(
                            message=AIMessageChunk(content=delta)
                        )
                        if run_manager:
                            run_manager.on_llm_new_token(delta, chunk=chunk)
                        yield chunk

                elif current_event_type == "response.completed":
                    # Final event carries the full response; extract usage.
                    resp = event_data.get("response", event_data)
                    raw_usage = resp.get("usage", {})
                    generation_info: Dict[str, Any] = {}
                    if raw_usage:
                        generation_info["usage"] = raw_usage
                    generation_info["status"] = resp.get("status", "completed")
                    generation_info["response_id"] = resp.get("id", "")
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(
                            content="",
                            additional_kwargs=generation_info,
                        ),
                        generation_info=generation_info,
                    )

    def _stream_usage_metadata(self, event_data: Dict[str, Any]) -> Optional[Any]:
        """Token usage carried by a stream event, as ``UsageMetadata`` (or None).

        Shared by ``_stream`` and ``_astream``. The provider decides which
        events carry usage (``Provider.chat_stream_usage``); the camelCase
        wire payload is mapped like the non-streaming path maps SDK objects.
        """
        usage = self._provider.chat_stream_usage(event_data)
        return OCIUtils.usage_metadata_from_dict(usage) if usage else None

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """
        Stream chat responses from OCI.

        Processes each event and yields chunks until the stream ends.
        """
        if self.use_responses_api:
            yield from self._stream_responses_api(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )
            return

        request = self._prepare_request(messages, stop=stop, stream=True, **kwargs)
        response = self._chat_with_param_retry(request)
        tool_call_ids: Dict[int, str] = {}
        # Per-stream toolCalls position -> logical index routing map, owned
        # here (not on the shared provider) so concurrent streams on one
        # ChatOCIGenAI instance can't corrupt each other's tool-call routing.
        active_tool_call_indices: Dict[int, int] = {}

        # Per-stream provider state (currently the GenericProvider's
        # incremental <tool_call> XML buffer used for Hermes/Llama-style DAC
        # fine-tunes). Owned by this call and passed into the provider on
        # every event, so concurrent streams sharing one chat-model instance
        # can't corrupt each other's parsing state. Providers that predate
        # the hook fall back to their legacy instance-level state.
        new_state = getattr(self._provider, "new_stream_state", None)
        stream_state = new_state() if new_state is not None else None
        state_kwargs: Dict[str, Any] = (
            {"stream_state": stream_state} if stream_state is not None else {}
        )
        if stream_state is None:
            reset = getattr(self._provider, "reset_stream_state", None)
            if reset is not None:
                reset()

        for event in response.data.events():
            # OCI GenAI terminates some chat streams (observed on Meta Llama
            # models) with an OpenAI-style ``data: [DONE]`` sentinel that is
            # not JSON. Skip it (and empty keep-alive frames) instead of
            # failing the whole stream with a JSONDecodeError.
            if is_sse_sentinel(event.data):
                continue
            event_data = json.loads(event.data)

            if self._provider.is_chat_stream_usage_only(event_data):
                # GENERIC-format models report token usage (requested via
                # stream_options.is_include_usage in _prepare_request) as one
                # extra usage-only event after the finish event. Surface it on
                # an empty chunk so the merged message carries usage_metadata
                # like invoke does, instead of routing it through the content
                # path as a spurious empty delta that drops the counts.
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        usage_metadata=self._stream_usage_metadata(event_data),
                    )
                )
                continue

            if not self._provider.is_chat_stream_end(event_data):
                # Process streaming content
                delta = self._provider.chat_stream_to_text(event_data, **state_kwargs)
                tool_call_chunks = self._provider.process_stream_tool_calls(
                    event_data,
                    tool_call_ids,
                    active_tool_call_indices=active_tool_call_indices,
                    **state_kwargs,
                )

                # Surface incremental reasoning (e.g. xAI Grok, OpenAI o-series)
                # so the merged message exposes a standard ``reasoning`` content
                # block, matching the non-streaming path. Absent for models that
                # don't emit reasoning, in which case nothing is added.
                reasoning_delta = self._provider.chat_stream_to_reasoning(event_data)
                additional_kwargs = (
                    {"reasoning_content": reasoning_delta} if reasoning_delta else {}
                )

                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=delta,
                        additional_kwargs=additional_kwargs,
                        tool_call_chunks=tool_call_chunks,
                    )
                )
                if run_manager:
                    run_manager.on_llm_new_token(delta, chunk=chunk)
                yield chunk
            else:
                # Flush any text the provider was holding back waiting on a
                # potential <tool_call> opener; emit it as a final delta so
                # callers don't lose trailing characters.
                if stream_state is not None:
                    tail = stream_state.flush()
                else:
                    flush = getattr(self._provider, "flush_stream_state", None)
                    tail = flush() if flush is not None else ""
                if tail:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=tail))

                generation_info = self._provider.chat_stream_generation_info(event_data)
                if self.model_id:
                    generation_info.setdefault("model_name", self.model_id)
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content="",
                        additional_kwargs=generation_info,
                        # COHERE-format models attach usage to the finish event.
                        usage_metadata=self._stream_usage_metadata(event_data),
                    ),
                    generation_info=generation_info,
                )


class ChatOCIOpenAI(ChatOpenAI):
    """A custom OCI OpenAI client implementation conforming to OpenAI Responses API.

    Setup:
      Install ``openai`` and ``langchain-openai``.

      .. code-block:: bash

          pip install -U openai langchain-openai langchain-oci

    Attributes:
        auth (httpx.Auth): Authentication handler for OCI request signing.
        compartment_id (str): OCI compartment ID for resource isolation
        model (str): Name of OpenAI model to use.
        conversation_store_id (str | None): Conversation Store Id to use
                                            when generating responses.
                                            Must be provided if store is set to False
        region (str | None): The OCI service region, e.g., 'us-chicago-1'.
                             Must be provided if service_endpoint and base_url are None
        service_endpoint (str | None): The OCI service endpoint. when service_endpoint
                                       is provided, the region will be ignored.
        base_url (str | None): The OCI service full path URL.
                               when base_url is provided, the region
                               and service_endpoint will be ignored.

    Instantiate:
        .. code-block:: python

            from oci_openai import OciResourcePrincipalAuth
            from langchain_oci import ChatOCIOpenAI

            client = ChatOCIOpenAI(
                auth=OciResourcePrincipalAuth(),
                compartment_id=COMPARTMENT_ID,
                region="us-chicago-1",
                model=MODEL,
                conversation_store_id=CONVERSATION_STORE_ID,
            )

    Invoke:
        .. code-block:: python

            messages = [
                (
                    "system",
                    "You are a helpful translator. Translate the user
                     sentence to French.",
                ),
                ("human", "I love programming."),
            ]
            response = client.invoke(messages)

    Prompt Chaining:
        .. code-block:: python

            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "You are a helpful assistant that translates
                        {input_language} to {output_language}.",
                    ),
                    ("human", "{input}"),
                ]
            )
            chain = prompt | client
            response = chain.invoke(
                {
                    "input_language": "English",
                    "output_language": "German",
                    "input": "I love programming.",
                }
            )

    Function Calling:
        .. code-block:: python

            class GetWeather(BaseModel):
                location: str = Field(
                    ..., description="The city and state, e.g. San Francisco, CA"
                )


            llm_with_tools = client.bind_tools([GetWeather])
            ai_msg = llm_with_tools.invoke(
                "what is the weather like in San Francisco",
            )
            response = ai_msg.tool_calls

    Web Search:
        .. code-block:: python

            tool = {"type": "web_search_preview"}
            llm_with_tools = client.bind_tools([tool])
            response = llm_with_tools.invoke("What was a
            positive news story from today?")

    Hosted MCP Calling:
        .. code-block:: python

             llm_with_mcp_tools = client.bind_tools(
                [
                    {
                        "type": "mcp",
                        "server_label": "deepwiki",
                        "server_url": "https://mcp.deepwiki.com/mcp",
                        "require_approval": "never",
                    }
                ]
            )
            response = llm_with_mcp_tools.invoke(
                "What transport protocols does the 2025-03-26 version of the MCP "
                "spec (modelcontextprotocol/modelcontextprotocol) support?"
            )

    Chat Completions transport (``use_responses_api=False``):
        Opt in to OCI's OpenAI Chat Completions passthrough at
        ``/openai/v1/chat/completions`` for stateless calls and for OpenAI
        features that are only exposed on Chat Completions (not the
        Responses API). The most common motivator today is
        ``input_audio`` against audio-capable models such as
        ``openai.gpt-audio``, which neither the OCI-native chat endpoint
        nor the OpenAI Responses passthrough accept. The same flag covers
        any other Chat-Completions-only OpenAI feature surfaced through
        ``langchain-openai``. ``conversation_store_id`` is not used on
        this path.

        Worked example (audio input):

        .. code-block:: python

            from langchain_core.messages import HumanMessage
            from langchain_oci import ChatOCIOpenAI
            from oci_openai import OciUserPrincipalAuth

            client = ChatOCIOpenAI(
                auth=OciUserPrincipalAuth(profile_name="DEFAULT"),
                compartment_id=COMPARTMENT_ID,
                region="us-chicago-1",
                model="openai.gpt-audio",
                use_responses_api=False,
            )
            response = client.invoke(
                [
                    HumanMessage(
                        content=[
                            {"type": "text", "text": "What do you hear?"},
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": "<base64-wav>",
                                    "format": "wav",
                                },
                            },
                        ]
                    )
                ]
            )
    """

    @model_validator(mode="before")
    @classmethod
    def validate_openai(cls, values: Any) -> Any:
        """Checks if langchain_openai is installed."""
        if not importlib.util.find_spec("langchain_openai"):
            raise ImportError(
                "Could not import langchain_openai package. "
                "Please install it with `pip install langchain_openai`."
            )
        return values

    def __init__(
        self,
        auth: httpx.Auth,
        compartment_id: str,
        model: str,
        conversation_store_id: Optional[str] = None,
        region: Optional[str] = None,
        service_endpoint: Optional[str] = None,
        base_url: Optional[str] = None,
        use_responses_api: bool = True,
        **kwargs: Any,
    ):
        """Initialize the OCI OpenAI client.

        Args:
            use_responses_api: Selects the OCI OpenAI transport. ``True``
                (default) targets the Responses passthrough at
                ``/openai/v1/responses`` and preserves existing behavior —
                this is the path for Responses-API features such as
                conversation store, hosted MCP, and web search. ``False``
                targets the Chat Completions passthrough at
                ``/openai/v1/chat/completions``, which is the right
                transport for stateless calls and for OpenAI features
                exposed only on Chat Completions. The motivating example
                is ``input_audio`` against audio-capable models such as
                ``openai.gpt-audio`` — see the class docstring — but the
                same opt-in covers any other Chat-Completions-only OpenAI
                feature surfaced through ``langchain-openai``.
                ``conversation_store_id`` and ``store`` are ignored when
                ``use_responses_api=False`` because they're
                Responses-API-only concepts.
        """
        try:
            from oci_openai.oci_openai import _resolve_base_url
        except ImportError as e:
            raise ImportError(
                "Could not import _resolve_base_url. "
                "Please install: pip install oci-openai"
            ) from e

        http_client = kwargs.pop("http_client", None)
        http_async_client = kwargs.pop("http_async_client", None)
        if use_responses_api:
            default_headers = _build_headers(
                compartment_id=compartment_id,
                conversation_store_id=conversation_store_id,
                **kwargs,
            )
            extra_super_kwargs: Dict[str, Any] = {"output_version": OUTPUT_VERSION}
        else:
            # Chat Completions transport is stateless on OCI's side, so we
            # drop the Responses-API-only knobs: `output_version`,
            # `conversation_store_id`, and the `store` kwarg (the
            # /chat/completions endpoint rejects it).
            default_headers = _build_chat_completions_headers(compartment_id)
            kwargs.pop("store", None)
            extra_super_kwargs = {}
        default_headers["Accept-Encoding"] = ACCEPT_ENCODING

        super().__init__(
            model=model,
            api_key=SecretStr(API_KEY),
            http_client=http_client
            or DefaultHttpxClient(
                auth=auth,
                headers=default_headers,
            ),
            http_async_client=http_async_client
            or DefaultAsyncHttpxClient(
                auth=auth,
                headers=default_headers,
            ),
            base_url=_resolve_base_url(
                region=region, service_endpoint=service_endpoint, base_url=base_url
            ),
            use_responses_api=use_responses_api,
            **extra_super_kwargs,
            **kwargs,
        )
