# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""ChatOCIGenAI(use_responses_api=True) must not drop tools silently.

The Responses API transport of ChatOCIGenAI builds a text-only payload (see
``_call_responses_api``). Before this check, ``bind_tools`` and
``with_structured_output`` on that transport sent the request without the
tools or the response format and the model answered in prose (#386). The
request must now fail before anything reaches the service.
"""

from typing import Any, Literal
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from langchain_oci.chat_models.oci_generative_ai import ChatOCIGenAI

MODEL = "openai.gpt-6.2"
MATCH = r"use_responses_api=True.*ChatOCIOpenAI"


class GetWeather(BaseModel):
    """Get the weather for a city."""

    city: str


def _llm(**kwargs: Any) -> ChatOCIGenAI:
    return ChatOCIGenAI(
        model_id=MODEL,
        client=MagicMock(),
        service_endpoint="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
        compartment_id="ocid1.compartment.oc1..test",
        use_responses_api=True,
        **kwargs,
    )


@pytest.fixture()
def post() -> Any:
    with patch("requests.post") as mocked:
        yield mocked


def test_bind_tools_invoke_raises_before_the_request(post: Any) -> None:
    llm = _llm().bind_tools([GetWeather])
    with pytest.raises(ValueError, match=MATCH) as exc:
        llm.invoke([HumanMessage(content="weather in Rome?")])
    assert "tools" in str(exc.value)
    post.assert_not_called()


def test_bind_tools_stream_raises_before_the_request(post: Any) -> None:
    llm = _llm().bind_tools([GetWeather])
    with pytest.raises(ValueError, match=MATCH):
        list(llm.stream([HumanMessage(content="weather in Rome?")]))
    post.assert_not_called()


async def test_bind_tools_ainvoke_raises_before_the_request(post: Any) -> None:
    llm = _llm().bind_tools([GetWeather])
    with pytest.raises(ValueError, match=MATCH):
        await llm.ainvoke([HumanMessage(content="weather in Rome?")])
    post.assert_not_called()


async def test_bind_tools_astream_raises_before_the_request(post: Any) -> None:
    llm = _llm().bind_tools([GetWeather])
    with pytest.raises(ValueError, match=MATCH):
        async for _ in llm.astream([HumanMessage(content="weather in Rome?")]):
            pass
    post.assert_not_called()


def test_tool_choice_alone_raises(post: Any) -> None:
    llm = _llm().bind(tool_choice="auto")
    with pytest.raises(ValueError, match=MATCH) as exc:
        llm.invoke([HumanMessage(content="hi")])
    assert "tool_choice" in str(exc.value)
    post.assert_not_called()


@pytest.mark.parametrize("method", ["function_calling", "json_schema", "json_mode"])
def test_with_structured_output_raises(
    post: Any, method: Literal["function_calling", "json_schema", "json_mode"]
) -> None:
    llm = _llm().with_structured_output(GetWeather, method=method)
    with pytest.raises(ValueError, match=MATCH):
        llm.invoke([HumanMessage(content="weather in Rome?")])
    post.assert_not_called()


def test_response_format_in_model_kwargs_raises(post: Any) -> None:
    llm = _llm(model_kwargs={"response_format": {"type": "JSON_OBJECT"}})
    with pytest.raises(ValueError, match=MATCH) as exc:
        llm.invoke([HumanMessage(content="hi")])
    assert "response_format" in str(exc.value)
    post.assert_not_called()


def test_the_error_names_every_unsupported_option(post: Any) -> None:
    llm = _llm(model_kwargs={"response_format": {"type": "JSON_OBJECT"}}).bind_tools(
        [GetWeather], tool_choice="required"
    )
    with pytest.raises(ValueError, match=r"tools, tool_choice, response_format"):
        llm.invoke([HumanMessage(content="hi")])
    post.assert_not_called()


def test_plain_text_requests_still_go_through() -> None:
    llm = _llm()
    request = llm._prepare_request(
        [HumanMessage(content="hi")], stop=None, stream=False
    )
    assert request.chat_request.tools is None
    assert request.chat_request.response_format is None


def test_the_chat_api_transport_keeps_its_tools() -> None:
    llm = ChatOCIGenAI(model_id=MODEL, client=MagicMock(), use_responses_api=False)
    request = llm._prepare_request(
        [HumanMessage(content="hi")],
        stop=None,
        stream=False,
        tools=[llm._provider.convert_to_oci_tool(GetWeather)],
    )
    assert request.chat_request.tools is not None
    assert request.chat_request.tools[0].name == "GetWeather"
