# Copyright (c) 2025 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Integration tests for response_format feature with OCI Generative AI chat models.

These tests verify that the response_format parameter works correctly with real
OCI Generative AI API calls for both JSON mode and JSON schema mode.

## Prerequisites

1. **OCI Authentication**: Set up OCI authentication with security token:
   ```bash
   oci session authenticate
   ```

2. **Environment Variables**: Export the following:
   ```bash
   export OCI_COMPARTMENT_ID="ocid1.compartment.oc1..your-compartment-id"
   export OCI_REGION="us-chicago-1"  # Optional, defaults to us-chicago-1
   export OCI_AUTH_TYPE="SECURITY_TOKEN"  # Optional, defaults to SECURITY_TOKEN
   export OCI_CONFIG_PROFILE="DEFAULT"  # Optional, defaults to DEFAULT
   ```

3. **OCI Config**: Ensure `~/.oci/config` exists with DEFAULT profile

## Running the Tests

Run all integration tests:
```bash
cd libs/oci
pytest tests/integration_tests/chat_models/test_response_format.py -v
```

Run specific test:
```bash
pytest tests/integration_tests/chat_models/\
test_response_format.py::test_json_mode_meta_llama -v
```

## What These Tests Verify

1. **JSON Mode**: Models return valid JSON when using {"type": "JSON_OBJECT"}
2. **JSON Schema Mode**: Models follow specific JSON schemas when provided
3. **Multi-Vendor**: Works for both Meta Llama and Cohere models
4. **Structured Output**: with_structured_output integration works end-to-end
"""

import json
import os

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from langchain_oci.chat_models import ChatOCIGenAI

from ..live_models import chat_model, chat_models, family_models

_META = chat_models("meta", 2)
_COHERE = chat_models("cohere", 1)
_META_COHERE = _META[:1] + _COHERE
_GOOGLE = chat_models("google", 1)
_LLAMA_4 = family_models(r"^meta\.llama-4-", n=1)
_GROK_NON_REASONING = family_models(r"^xai\..*non-reasoning$", n=1)
_OPENAI = chat_models("openai", 3)
# For the agent test, which mixes function tools with a JSON schema: the newest
# reasoning models reject function tools on chat completions unless reasoning
# effort is turned off, and gpt-4.1-mini repeats the JSON object in its reply.
_OPENAI_GPT_4_1 = family_models(r"^openai\.gpt-4\.1$", n=1)


def _live_model(vendor: str) -> str:
    return chat_model(vendor) or pytest.skip(f"no live {vendor} chat model")


def create_chat_model(model_id: str, response_format=None, **kwargs):
    """Create a ChatOCIGenAI instance for testing."""
    compartment_id = os.environ.get("OCI_COMPARTMENT_ID")
    if not compartment_id:
        pytest.skip("OCI_COMPARTMENT_ID not set")

    region = os.getenv("OCI_REGION", "us-chicago-1")
    endpoint = f"https://inference.generativeai.{region}.oci.oraclecloud.com"

    if model_id.startswith("openai."):
        model_kwargs = {"temperature": 0.1, "max_completion_tokens": 1024}
    else:
        model_kwargs = {"temperature": 0.1, "max_tokens": 512}
    if response_format:
        model_kwargs["response_format"] = response_format

    return ChatOCIGenAI(
        model_id=model_id,
        service_endpoint=endpoint,
        compartment_id=compartment_id,
        model_kwargs=model_kwargs,
        auth_type=os.environ.get("OCI_AUTH_TYPE", "API_KEY"),
        auth_profile=os.environ.get("OCI_CONFIG_PROFILE", "DEFAULT"),
        auth_file_location=os.path.expanduser("~/.oci/config"),
        **kwargs,
    )


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _META_COHERE)
def test_json_mode_basic(model_id: str):
    """Test basic JSON mode with response_format parameter.

    This test verifies that when response_format={"type": "JSON_OBJECT"} is set,
    the model returns valid JSON output.
    """
    llm = create_chat_model(model_id)
    llm_with_json = llm.bind(response_format={"type": "JSON_OBJECT"})

    response = llm_with_json.invoke(
        [
            HumanMessage(
                content="List three colors in JSON format with a 'colors' array."
            )
        ]
    )

    # Verify response is valid JSON
    try:
        parsed = json.loads(response.content)
        assert isinstance(parsed, dict), "Response should be a JSON object"
        assert "colors" in parsed or "colour" in parsed, "Should contain colors array"
    except json.JSONDecodeError as e:
        pytest.fail(f"Response is not valid JSON: {e}\nContent: {response.content}")


@pytest.mark.requires("oci")
def test_json_mode_meta_llama():
    """Test JSON mode specifically with Meta Llama models."""
    model_id = _live_model("meta")
    llm = create_chat_model(model_id, response_format={"type": "JSON_OBJECT"})

    response = llm.invoke(
        [
            HumanMessage(
                content=(
                    "Create a JSON object with a person's name and age. "
                    "Name: Alice, Age: 30"
                )
            )
        ]
    )

    # Verify valid JSON
    try:
        parsed = json.loads(response.content)
        assert isinstance(parsed, dict)
        # Check for common variations in key names
        has_name = any(
            k.lower() in ["name", "person", "alice"] for k in str(parsed).lower()
        )
        has_age = "30" in str(parsed) or "age" in str(parsed).lower()
        assert has_name or has_age, f"Should contain person info: {parsed}"
    except json.JSONDecodeError as e:
        pytest.fail(f"Meta Llama JSON mode failed: {e}\nContent: {response.content}")


@pytest.mark.requires("oci")
def test_json_mode_cohere():
    """Test JSON mode specifically with Cohere models."""
    model_id = _live_model("cohere")
    llm = create_chat_model(model_id, response_format={"type": "JSON_OBJECT"})

    response = llm.invoke(
        [
            HumanMessage(
                content=(
                    "Generate a JSON object with a book title and author. "
                    "Use 'title' and 'author' as keys."
                )
            )
        ]
    )

    # Verify valid JSON
    try:
        parsed = json.loads(response.content)
        assert isinstance(parsed, dict)
        # Cohere should follow instructions closely
        assert len(parsed) >= 1, f"Should have at least one key: {parsed}"
    except json.JSONDecodeError as e:
        pytest.fail(f"Cohere JSON mode failed: {e}\nContent: {response.content}")


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _META_COHERE)
def test_with_structured_output_json_mode(model_id: str):
    """Test with_structured_output using json_mode method.

    This verifies the integration between response_format and LangChain's
    structured output feature using JSON mode.
    """

    class Person(BaseModel):
        """A person with name and age."""

        name: str = Field(description="The person's name")
        age: int = Field(description="The person's age")

    llm = create_chat_model(model_id)
    structured_llm = llm.with_structured_output(Person, method="json_mode")

    result = structured_llm.invoke(
        "Tell me about a person named Bob who is 25 years old."
    )

    # Verify we got a Person object
    assert isinstance(result, Person), (
        f"Should return Person object, got {type(result)}"
    )
    assert hasattr(result, "name"), "Should have name attribute"
    assert hasattr(result, "age"), "Should have age attribute"

    # Verify the content is reasonable (some models might not follow exactly)
    # Just check that we got some data
    assert result.name, "Name should not be empty"
    assert result.age > 0, "Age should be positive"


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _META_COHERE)
def test_with_structured_output_json_schema(model_id: str):
    """Test with_structured_output using json_schema method.

    This verifies that JSON schema mode works with the OCI API and properly
    constrains the output to match the provided schema.

    Supports both Generic models (Meta, Mistral) and Cohere models.
    """

    class Product(BaseModel):
        """A product with details."""

        product_name: str = Field(description="Name of the product")
        price: float = Field(description="Price in USD")
        in_stock: bool = Field(description="Whether the product is in stock")

    llm = create_chat_model(model_id)
    structured_llm = llm.with_structured_output(Product, method="json_schema")

    result = structured_llm.invoke(
        "Create a product: Laptop, $999.99, available in stock"
    )

    # Verify we got a Product object with correct types
    assert isinstance(result, Product), (
        f"Should return Product object, got {type(result)}"
    )
    assert isinstance(result.product_name, str), "product_name should be string"
    assert isinstance(result.price, (int, float)), "price should be numeric"
    assert isinstance(result.in_stock, bool), "in_stock should be boolean"

    # Verify reasonable values
    assert result.product_name, "product_name should not be empty"
    assert result.price > 0, "price should be positive"


@pytest.mark.requires("oci")
def test_response_format_via_model_kwargs():
    """Test that response_format works when passed via model_kwargs.

    This tests an alternative way to set response_format at initialization time.
    """
    compartment_id = os.environ.get("OCI_COMPARTMENT_ID")
    if not compartment_id:
        pytest.skip("OCI_COMPARTMENT_ID not set")

    model_id = _live_model("meta")
    region = os.getenv("OCI_REGION", "us-chicago-1")
    endpoint = f"https://inference.generativeai.{region}.oci.oraclecloud.com"

    llm = ChatOCIGenAI(
        model_id=model_id,
        service_endpoint=endpoint,
        compartment_id=compartment_id,
        model_kwargs={
            "temperature": 0.1,
            "max_tokens": 512,
            "response_format": {"type": "JSON_OBJECT"},
        },
        auth_type=os.environ.get("OCI_AUTH_TYPE", "API_KEY"),
        auth_profile=os.environ.get("OCI_CONFIG_PROFILE", "DEFAULT"),
        auth_file_location=os.path.expanduser("~/.oci/config"),
    )

    response = llm.invoke(
        [HumanMessage(content="Create a JSON with a list of two fruits.")]
    )

    # Verify valid JSON
    try:
        parsed = json.loads(response.content)  # type: ignore
        assert isinstance(parsed, dict), "Response should be a JSON object"
    except json.JSONDecodeError as e:
        pytest.fail(
            f"model_kwargs response_format failed: {e}\nContent: {response.content}"
        )


@pytest.mark.requires("oci")
def test_json_mode_complex_nested_structure():
    """Test JSON mode with a more complex nested structure request."""
    model_id = _live_model("cohere")
    llm = create_chat_model(model_id, response_format={"type": "JSON_OBJECT"})

    response = llm.invoke(
        [
            HumanMessage(
                content="""Create a JSON object representing a company with:
        - name: "TechCorp"
        - employees: array of 2 employees, each with name and role
        - founded: 2020"""
            )
        ]
    )

    # Verify valid JSON with nested structure
    try:
        parsed = json.loads(response.content)
        assert isinstance(parsed, dict), "Response should be a JSON object"

        # Check for reasonable structure (flexible since models vary)
        assert len(parsed) >= 1, "Should have at least one top-level key"

        # Try to verify it has some nested structure
        has_nested = any(isinstance(v, (dict, list)) for v in parsed.values())
        assert has_nested or len(str(parsed)) > 50, (
            "Should have some nested structure or substantial content"
        )

    except json.JSONDecodeError as e:
        pytest.fail(f"Complex JSON failed: {e}\nContent: {response.content}")


@pytest.mark.requires("oci")
def test_response_format_class_level():
    """Test response_format set at class initialization level."""
    model_id = _live_model("meta")
    llm = create_chat_model(model_id, response_format={"type": "JSON_OBJECT"})

    # Should work without bind()
    response = llm.invoke(
        [HumanMessage(content="Return JSON with a single key 'status' set to 'ok'")]
    )

    # Verify valid JSON
    try:
        parsed = json.loads(response.content)
        assert isinstance(parsed, dict), "Response should be a JSON object"
    except json.JSONDecodeError as e:
        pytest.fail(
            f"Class-level response_format failed: {e}\nContent: {response.content}"
        )


# ---------------------------------------------------------------------------
# Structured output: tool_choice and empty description fixes
# ---------------------------------------------------------------------------


@pytest.mark.requires("oci")
@pytest.mark.parametrize(
    "model_id", _META + _GOOGLE + _COHERE + _GROK_NON_REASONING + _OPENAI
)
def test_structured_output_no_docstring(model_id: str):
    """Pydantic models without docstrings must work with with_structured_output.

    Before the fix, Cohere crashed with 400 (empty description) and Gemini
    returned None (no tool_choice forcing the tool call).
    """

    class BugReport(BaseModel):
        title: str = Field(description="Short bug title")
        severity: str = Field(description="low, medium, high, or critical")
        steps_to_reproduce: str = Field(description="Steps to reproduce the bug")

    llm = create_chat_model(model_id)
    result = llm.with_structured_output(BugReport).invoke(
        "File a bug report: The login page returns a 500 error when the "
        "password contains special characters like & or #. This is critical "
        "because users cannot sign in."
    )

    assert result is not None, f"{model_id}: structured output returned None"
    assert isinstance(result, BugReport), f"{model_id}: wrong type {type(result)}"
    assert result.title, f"{model_id}: title is empty"
    assert result.severity, f"{model_id}: severity is empty"


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _META + _GOOGLE + _GROK_NON_REASONING + _OPENAI)
def test_structured_output_with_enum(model_id: str):
    """Structured output with enum fields and varied input."""
    from enum import Enum

    class Sentiment(str, Enum):
        POSITIVE = "positive"
        NEGATIVE = "negative"
        NEUTRAL = "neutral"

    class FeedbackAnalysis(BaseModel):
        """Analysis of customer feedback."""

        customer_intent: str = Field(description="What the customer wants")
        sentiment: Sentiment = Field(description="Overall sentiment")
        requires_followup: bool = Field(description="Whether a human should follow up")

    llm = create_chat_model(model_id)
    result = llm.with_structured_output(FeedbackAnalysis).invoke(
        "Analyze this support ticket: 'I have been waiting 3 weeks for my "
        "refund and nobody has responded to my emails. This is unacceptable. "
        "I want to speak to a manager immediately.'"
    )

    assert result is not None, f"{model_id}: returned None"
    assert isinstance(result, FeedbackAnalysis)
    assert result.customer_intent
    assert isinstance(result.sentiment, Sentiment)
    assert isinstance(result.requires_followup, bool)


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _GOOGLE + _LLAMA_4 + _OPENAI)
def test_structured_output_nested(model_id: str):
    """Structured output with nested Pydantic models and lists."""
    from typing import List

    class Ingredient(BaseModel):
        """A recipe ingredient."""

        name: str = Field(description="Ingredient name")
        quantity: str = Field(description="Amount needed")

    class Recipe(BaseModel):
        """A cooking recipe."""

        dish_name: str = Field(description="Name of the dish")
        cuisine: str = Field(description="Type of cuisine")
        ingredients: List[Ingredient] = Field(description="Required ingredients")
        prep_time_minutes: int = Field(description="Preparation time in minutes")

    llm = create_chat_model(model_id)
    result = llm.with_structured_output(Recipe).invoke(
        "Give me a recipe for a classic Italian margherita pizza."
    )

    assert result is not None, f"{model_id}: returned None"
    assert isinstance(result, Recipe)
    assert result.dish_name
    assert result.cuisine
    assert len(result.ingredients) >= 1
    assert all(isinstance(i, Ingredient) for i in result.ingredients)
    assert all(i.name for i in result.ingredients)
    assert result.prep_time_minutes > 0


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _GOOGLE + _LLAMA_4 + _GROK_NON_REASONING + _OPENAI)
def test_structured_output_deeply_nested(model_id: str):
    """Structured output with multiple nesting levels and mixed types."""
    from enum import Enum
    from typing import List

    class RiskLevel(str, Enum):
        LOW = "low"
        MEDIUM = "medium"
        HIGH = "high"

    class Metric(BaseModel):
        """A metric measurement."""

        name: str = Field(description="Metric name")
        value: str = Field(description="Measured value with unit")

    class ServiceHealth(BaseModel):
        """Health status of a service."""

        service_name: str = Field(description="Name of the service")
        status: str = Field(description="up or down")
        risk: RiskLevel = Field(description="Risk level")
        metrics: List[Metric] = Field(description="Key metrics")

    class InfraReport(BaseModel):
        """Infrastructure health report."""

        region: str = Field(description="Cloud region")
        services: List[ServiceHealth] = Field(description="Services")
        overall_risk: RiskLevel = Field(description="Overall risk")

    llm = create_chat_model(model_id)
    # Override token limit — deeply nested schemas need more room
    if model_id.startswith("openai."):
        llm.model_kwargs["max_completion_tokens"] = 4096
    else:
        llm.model_kwargs["max_tokens"] = 4096
    result = llm.with_structured_output(InfraReport).invoke(
        "Infrastructure report for us-east-1: API gateway is up, low risk, "
        "45ms latency. Database is up, medium risk, 85% CPU."
    )

    assert result is not None, f"{model_id}: returned None"
    assert isinstance(result, InfraReport)
    assert result.region
    assert len(result.services) >= 1
    for svc in result.services:
        assert isinstance(svc, ServiceHealth)
        assert svc.service_name
        assert isinstance(svc.risk, RiskLevel)
    assert isinstance(result.overall_risk, RiskLevel)


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _OPENAI)
def test_structured_output_openai_models(model_id: str):
    """Structured output on OpenAI commercial models via OCI GenAI.

    These models need max_completion_tokens instead of max_tokens.
    """
    compartment_id = os.environ.get("OCI_COMPARTMENT_ID")
    if not compartment_id:
        pytest.skip("OCI_COMPARTMENT_ID not set")

    profile = os.environ.get("OCI_CONFIG_PROFILE", "DEFAULT")
    region = os.getenv("OCI_REGION", "us-chicago-1")
    endpoint = f"https://inference.generativeai.{region}.oci.oraclecloud.com"

    class TicketSummary(BaseModel):
        ticket_id: str = Field(description="Ticket identifier")
        category: str = Field(description="Issue category")
        resolution: str = Field(description="Recommended resolution")

    llm = ChatOCIGenAI(
        model_id=model_id,
        service_endpoint=endpoint,
        compartment_id=compartment_id,
        model_kwargs={"temperature": 0.0, "max_completion_tokens": 1024},
        auth_type=os.environ.get("OCI_AUTH_TYPE", "API_KEY"),
        auth_profile=profile,
    )

    result = llm.with_structured_output(TicketSummary).invoke(
        "Summarize ticket JIRA-4521: User reports login timeout after "
        "password reset. Network team confirmed no outage. Likely a "
        "session cache issue — clear the auth cache and retry."
    )

    assert result is not None, f"{model_id}: returned None"
    assert isinstance(result, TicketSummary)
    assert result.ticket_id
    assert result.category
    assert result.resolution


class _CityWeather(BaseModel):
    """Weather report for a city."""

    city: str = Field(description="City name")
    temperature_c: float = Field(description="Temperature in degrees Celsius")


@pytest.mark.requires("oci")
@pytest.mark.parametrize(
    "model_id", _META[:1] + _COHERE + _GOOGLE + _GROK_NON_REASONING + _OPENAI[:1]
)
def test_openai_shaped_json_schema_via_bind_tools(model_id: str):
    """`bind_tools(response_format=<OpenAI-shaped dict>)` returns the schema.

    This is the call `create_agent` makes for its provider strategy.
    """
    # `langchain` 1.x (agents) is not installed on the oldest supported Python.
    structured_output = pytest.importorskip("langchain.agents.structured_output")
    strategy = structured_output.ProviderStrategy(_CityWeather)

    llm = create_chat_model(model_id)
    bound = llm.bind_tools([], **strategy.to_model_kwargs())

    response = bound.invoke("It is 21 degrees Celsius in Paris. Report the weather.")

    parsed = _CityWeather.model_validate_json(str(response.content))
    assert parsed.city.lower() == "paris"
    assert parsed.temperature_c == pytest.approx(21)


@pytest.mark.requires("oci")
@pytest.mark.parametrize("model_id", _OPENAI_GPT_4_1 + _GROK_NON_REASONING)
def test_create_agent_structured_response(model_id: str):
    """`create_agent(response_format=Schema)` picks the provider strategy for
    these model names and gets a structured response after a tool call."""
    from langchain_core.tools import tool

    # `langchain` 1.x (agents) is not installed on the oldest supported Python.
    agents = pytest.importorskip("langchain.agents")
    if not hasattr(agents, "create_agent"):
        pytest.skip("langchain.agents.create_agent is not available")

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return f"It is 21 degrees Celsius in {city}."

    agent = agents.create_agent(
        create_chat_model(model_id), tools=[get_weather], response_format=_CityWeather
    )
    result = agent.invoke(
        {"messages": [HumanMessage(content="What is the weather in Paris right now?")]}
    )

    # The tool has to run first; a structured answer alone could come from a
    # model that never called it.
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.name for m in tool_messages] == ["get_weather"]
    assert "21 degrees" in str(tool_messages[0].content)

    structured = result["structured_response"]
    assert isinstance(structured, _CityWeather)
    assert structured.city.lower() == "paris"
    assert structured.temperature_c == pytest.approx(21)
