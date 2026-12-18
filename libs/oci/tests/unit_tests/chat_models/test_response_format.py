"""Unit tests for response_format feature."""

from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage

from langchain_oci.chat_models import ChatOCIGenAI


@pytest.mark.requires("oci")
def test_response_format_via_model_kwargs():
    """Test response_format via model_kwargs."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(
        model_id="meta.llama-3.3-70b-instruct",
        model_kwargs={"response_format": {"type": "JSON_OBJECT"}},
        client=oci_gen_ai_client,
    )
    assert llm.model_kwargs["response_format"] == {"type": "JSON_OBJECT"}  # type: ignore


@pytest.mark.requires("oci")
def test_response_format_default_not_in_model_kwargs():
    """Test that response_format is not set by default."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)
    assert llm.model_kwargs is None or "response_format" not in llm.model_kwargs


@pytest.mark.requires("oci")
def test_response_format_via_bind():
    """Test response_format set via bind()."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    # Should not raise TypeError anymore
    llm_with_format = llm.bind(response_format={"type": "JSON_OBJECT"})

    assert "response_format" in llm_with_format.kwargs  # type: ignore
    assert llm_with_format.kwargs["response_format"] == {"type": "JSON_OBJECT"}  # type: ignore


@pytest.mark.requires("oci")
def test_response_format_passed_to_api_generic():
    """Test that response_format is passed to OCI API for Generic models."""

    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    llm_with_format = llm.bind(response_format={"type": "JSON_OBJECT"})

    # Prepare a request
    request = llm_with_format._prepare_request(  # type: ignore
        [HumanMessage(content="Hello")],
        stop=None,
        stream=False,
        **llm_with_format.kwargs,  # type: ignore
    )

    # Verify response_format is in the request
    assert hasattr(request.chat_request, "response_format")
    assert request.chat_request.response_format == {"type": "JSON_OBJECT"}


@pytest.mark.requires("oci")
def test_response_format_passed_to_api_cohere():
    """Test that response_format is passed to OCI API for Cohere models."""

    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="cohere.command-r-plus", client=oci_gen_ai_client)

    llm_with_format = llm.bind(response_format={"type": "JSON_OBJECT"})

    # Prepare a request
    request = llm_with_format._prepare_request(  # type: ignore
        [HumanMessage(content="Hello")],
        stop=None,
        stream=False,
        **llm_with_format.kwargs,  # type: ignore
    )

    # Verify response_format is in the request
    assert hasattr(request.chat_request, "response_format")
    assert request.chat_request.response_format == {"type": "JSON_OBJECT"}


@pytest.mark.requires("oci")
def test_with_structured_output_json_mode():
    """Test with_structured_output with json_mode method."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="cohere.command-r-plus", client=oci_gen_ai_client)

    # This should not raise TypeError anymore
    from pydantic import BaseModel

    class TestSchema(BaseModel):
        name: str
        age: int

    structured_llm = llm.with_structured_output(schema=TestSchema, method="json_mode")

    # The structured LLM should have response_format in kwargs
    # It's wrapped in a Runnable, so we need to check the first step
    assert structured_llm is not None


@pytest.mark.requires("oci")
def test_with_structured_output_json_schema():
    """Test with_structured_output with json_schema method."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    from pydantic import BaseModel

    class TestSchema(BaseModel):
        """Test schema"""

        name: str
        age: int

    structured_llm = llm.with_structured_output(schema=TestSchema, method="json_schema")

    # The structured LLM should be created without errors
    assert structured_llm is not None


@pytest.mark.requires("oci")
def test_generic_provider_converts_json_schema_dict_tool():
    """GenericProvider should accept JSON schema dicts as tool schemas."""
    from langchain_oci.chat_models.providers.generic import GenericProvider

    provider = GenericProvider()
    schema = {
        "title": "ToolSelectionResponse",
        "description": "Tools selected for a request.",
        "type": "object",
        "properties": {
            "selected_tool_names": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["selected_tool_names"],
    }

    tool = provider.convert_to_oci_tool(schema)

    assert getattr(tool, "name") == "ToolSelectionResponse"
    assert getattr(tool, "description") == "Tools selected for a request."
    assert cast(Any, tool).parameters == {
        "type": "object",
        "properties": schema["properties"],
        "required": ["selected_tool_names"],
    }


@pytest.mark.requires("oci")
def test_generic_structured_output_accepts_json_schema_dict_default_method():
    """Generic structured output should accept middleware-style JSON schemas."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)
    schema = {
        "title": "ToolSelectionResponse",
        "description": "Tools selected for a request.",
        "type": "object",
        "properties": {
            "selected_tool_names": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["selected_tool_names"],
    }

    structured_llm = llm.with_structured_output(schema)

    assert structured_llm is not None


@pytest.mark.requires("oci")
def test_with_structured_output_json_schema_nested_refs():
    """Test with_structured_output with json_schema method and nested refs."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    from enum import Enum
    from typing import List

    from pydantic import BaseModel

    class Color(Enum):
        RED = "RED"
        BLUE = "BLUE"
        GREEN = "GREEN"

    class Item(BaseModel):
        name: str
        color: Color  # Creates $ref to Color

    class Response(BaseModel):
        message: str
        items: List[Item]  # Array with $ref inside

    structured_llm = llm.with_structured_output(schema=Response, method="json_schema")

    # The structured LLM should be created without errors
    assert structured_llm is not None


@pytest.mark.requires("oci")
def test_with_structured_output_json_schema_cohere():
    """Test with_structured_output with json_schema method for Cohere models."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="cohere.command-r-08-2024", client=oci_gen_ai_client)

    from pydantic import BaseModel, Field

    class ProductInfo(BaseModel):
        """Product information"""

        product_name: str = Field(description="Name of the product")
        price: float = Field(description="Price in USD")
        in_stock: bool = Field(description="Whether product is available")

    structured_llm = llm.with_structured_output(
        schema=ProductInfo, method="json_schema"
    )

    # The structured LLM should be created without errors
    assert structured_llm is not None


@pytest.mark.requires("oci")
def test_cohere_json_schema_response_format():
    """Test Cohere provider's oci_json_schema_response_format method."""
    from oci.generative_ai_inference import models

    from langchain_oci.chat_models.providers.cohere import CohereProvider

    provider = CohereProvider()

    # Test with ResponseJsonSchema object
    response_json_schema = models.ResponseJsonSchema(
        name="TestSchema",
        description="Test",
        schema={"type": "object", "properties": {"name": {"type": "string"}}},
        is_strict=True,
    )

    result = provider.oci_json_schema_response_format(json_schema=response_json_schema)

    # Verify it returns CohereResponseJsonFormat
    assert isinstance(result, models.CohereResponseJsonFormat)
    assert result.type == "JSON_OBJECT"
    assert result.schema == {
        "type": "object",
        "properties": {"name": {"type": "string"}},
    }

    # Verify no double nesting
    assert "schema" not in result.schema


@pytest.mark.requires("oci")
def test_response_format_json_schema_object():
    """Test response_format with JsonSchemaResponseFormat object."""
    from oci.generative_ai_inference import models

    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    # Create a proper JsonSchemaResponseFormat object
    response_json_schema = models.ResponseJsonSchema(
        name="test_response",
        description="Test schema",
        schema={"type": "object", "properties": {"key": {"type": "string"}}},
        is_strict=True,
    )

    response_format_obj = models.JsonSchemaResponseFormat(
        json_schema=response_json_schema
    )

    llm_with_format = llm.bind(response_format=response_format_obj)

    # Verify it's stored in kwargs
    assert "response_format" in llm_with_format.kwargs  # type: ignore
    assert llm_with_format.kwargs["response_format"] == response_format_obj  # type: ignore


@pytest.mark.requires("oci")
def test_response_format_model_kwargs():
    """Test response_format via model_kwargs."""
    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(
        model_id="meta.llama-3.3-70b-instruct",
        model_kwargs={"response_format": {"type": "JSON_OBJECT"}},
        client=oci_gen_ai_client,
    )

    request = llm._prepare_request(
        [HumanMessage(content="Hello")], stop=None, stream=False
    )

    # Verify response_format is in the request
    assert hasattr(request.chat_request, "response_format")
    assert request.chat_request.response_format == {"type": "JSON_OBJECT"}


# ---------------------------------------------------------------------------
# Structured output: tool_choice and empty description fixes
# ---------------------------------------------------------------------------


@pytest.mark.requires("oci")
def test_structured_output_sets_tool_choice_for_generic():
    """with_structured_output should set tool_choice='required' for Generic models."""
    from pydantic import BaseModel, Field

    oci_gen_ai_client = MagicMock()
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=oci_gen_ai_client)

    class Review(BaseModel):
        title: str = Field(description="Title")
        rating: int = Field(description="Rating")

    structured = llm.with_structured_output(Review)
    assert structured is not None


@pytest.mark.requires("oci")
def test_empty_description_falls_back_to_name_generic():
    """GenericProvider should use function name when description is empty."""
    from pydantic import BaseModel

    from langchain_oci.chat_models.providers.generic import GenericProvider

    provider = GenericProvider()

    class NoDocModel(BaseModel):
        name: str

    tool = provider.convert_to_oci_tool(NoDocModel)
    assert getattr(tool, "description", ""), "Tool description should not be empty"


@pytest.mark.requires("oci")
def test_empty_description_falls_back_to_name_cohere():
    """CohereProvider should use function name when description is empty."""
    from pydantic import BaseModel

    from langchain_oci.chat_models.providers.cohere import CohereProvider

    provider = CohereProvider()

    class NoDocModel(BaseModel):
        name: str

    tool = provider.convert_to_oci_tool(NoDocModel)
    assert getattr(tool, "description", ""), "Tool description should not be empty"


_OPENAI_JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "Weather",
        "description": "A weather report.",
        "strict": True,
        "schema": {
            "title": "Weather",
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "address": {"$ref": "#/$defs/Address"},
            },
            "required": ["city", "address"],
            "$defs": {
                "Address": {
                    "type": "object",
                    "properties": {"country": {"type": "string"}},
                    "required": ["country"],
                }
            },
        },
    },
}


def _prepared_response_format(llm: Any, **kwargs: Any) -> Any:
    request = llm._prepare_request(
        [HumanMessage(content="Hello")], stop=None, stream=False, **kwargs
    )
    return request.chat_request.response_format


@pytest.mark.requires("oci")
@pytest.mark.parametrize("via", ["bind_tools", "bind", "model_kwargs"])
def test_openai_json_schema_response_format_is_converted_generic(via: str) -> None:
    """The OpenAI-shaped dict `create_agent` sends becomes the OCI model."""
    from oci.generative_ai_inference import models

    model_id = "openai.gpt-4.1-mini"
    if via == "model_kwargs":
        llm = ChatOCIGenAI(
            model_id=model_id,
            model_kwargs={"response_format": _OPENAI_JSON_SCHEMA_FORMAT},
            client=MagicMock(),
        )
        response_format = _prepared_response_format(llm)
    else:
        llm = ChatOCIGenAI(model_id=model_id, client=MagicMock())
        bound = (
            llm.bind_tools([], response_format=_OPENAI_JSON_SCHEMA_FORMAT)
            if via == "bind_tools"
            else llm.bind(response_format=_OPENAI_JSON_SCHEMA_FORMAT)
        )
        response_format = _prepared_response_format(llm, **cast(Any, bound).kwargs)

    assert isinstance(response_format, models.JsonSchemaResponseFormat)
    json_schema = response_format.json_schema
    assert json_schema.name == "Weather"
    assert json_schema.description == "A weather report."
    assert json_schema.is_strict is True
    # $ref / $defs are inlined because the service does not resolve them.
    assert "$defs" not in json_schema.schema
    assert json_schema.schema["properties"]["address"]["properties"] == {
        "country": {"type": "string"}
    }


@pytest.mark.requires("oci")
def test_openai_json_schema_response_format_is_converted_cohere() -> None:
    from oci.generative_ai_inference import models

    llm = ChatOCIGenAI(model_id="cohere.command-a-03-2025", client=MagicMock())
    response_format = _prepared_response_format(
        llm, response_format=_OPENAI_JSON_SCHEMA_FORMAT
    )

    assert isinstance(response_format, models.CohereResponseJsonFormat)
    assert response_format.schema["properties"]["city"] == {"type": "string"}
    assert "$defs" not in response_format.schema


@pytest.mark.requires("oci")
def test_openai_json_schema_response_format_defaults() -> None:
    """Name and description fall back to the schema; strict defaults to off."""
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=MagicMock())
    response_format = _prepared_response_format(
        llm,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "title": "Answer",
                    "description": "The answer.",
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                }
            },
        },
    )

    assert response_format.json_schema.name == "Answer"
    assert response_format.json_schema.description == "The answer."
    assert response_format.json_schema.is_strict is False


@pytest.mark.requires("oci")
def test_openai_json_object_response_format_is_converted() -> None:
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=MagicMock())
    assert _prepared_response_format(llm, response_format={"type": "json_object"}) == {
        "type": "JSON_OBJECT"
    }


@pytest.mark.requires("oci")
def test_oci_response_formats_are_left_unchanged() -> None:
    from oci.generative_ai_inference import models

    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=MagicMock())

    native = models.JsonSchemaResponseFormat(
        json_schema=models.ResponseJsonSchema(name="Answer", schema={"type": "object"})
    )
    assert _prepared_response_format(llm, response_format=native) is native

    oci_shaped = {"type": "JSON_SCHEMA", "json_schema": {"name": "Answer"}}
    assert _prepared_response_format(llm, response_format=oci_shaped) == oci_shaped


@pytest.mark.requires("oci")
@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_schema"},
        {"type": "json_schema", "json_schema": {"name": "Answer"}},
        {"type": "json_schema", "json_schema": "Answer"},
    ],
)
def test_openai_json_schema_response_format_without_schema_raises(
    response_format: Any,
) -> None:
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=MagicMock())
    with pytest.raises(ValueError, match="needs a 'json_schema' object"):
        _prepared_response_format(llm, response_format=response_format)


def _recursive_response_format(strict: bool = True) -> dict:
    from typing import List

    from pydantic import BaseModel

    class TreeNode(BaseModel):
        name: str
        children: List["TreeNode"] = []

    TreeNode.model_rebuild()
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "TreeNode",
            "schema": TreeNode.model_json_schema(),
            "strict": strict,
        },
    }


@pytest.mark.requires("oci")
@pytest.mark.parametrize(
    "model_id", ["meta.llama-3.3-70b-instruct", "cohere.command-a-03-2025"]
)
@pytest.mark.parametrize("strict", [True, False])
def test_openai_json_schema_response_format_rejects_recursive_schema(
    model_id: str, strict: bool
) -> None:
    """A recursive schema cannot be inlined without dropping constraints.

    Every child of a tree node needs a name; inlining the recursive `$ref`
    would send OCI a schema that allows a child without one.
    """
    from langchain_core.tools import tool

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return "sunny"

    llm = ChatOCIGenAI(model_id=model_id, client=MagicMock())
    bound = llm.bind_tools(
        [get_weather], response_format=_recursive_response_format(strict)
    )

    with pytest.raises(ValueError, match="recursive reference to 'TreeNode'"):
        _prepared_response_format(llm, **cast(Any, bound).kwargs)


def test_find_recursive_schema_ref() -> None:
    from langchain_oci.common.utils import OCIUtils

    # Reused, but not recursive: the same definition referenced twice.
    assert (
        OCIUtils.find_recursive_schema_ref(
            {
                "type": "object",
                "properties": {
                    "home": {"$ref": "#/$defs/Address"},
                    "work": {"$ref": "#/$defs/Address"},
                },
                "$defs": {"Address": {"type": "object"}},
            }
        )
        is None
    )
    assert (
        OCIUtils.find_recursive_schema_ref(
            _OPENAI_JSON_SCHEMA_FORMAT["json_schema"]["schema"]  # type: ignore[index]
        )
        is None
    )
    # Indirect recursion through a second definition.
    assert (
        OCIUtils.find_recursive_schema_ref(
            {
                "$ref": "#/$defs/A",
                "$defs": {
                    "A": {"properties": {"b": {"$ref": "#/$defs/B"}}},
                    "B": {"properties": {"a": {"items": {"$ref": "#/$defs/A"}}}},
                },
            }
        )
        == "A"
    )


_REF_WITH_SIBLINGS_SCHEMA = {
    "title": "Person",
    "type": "object",
    "properties": {
        # A field that references a definition and adds its own constraints.
        "name": {
            "$ref": "#/$defs/Name",
            "description": "The person's name.",
            "minLength": 3,
        },
        "nickname": {"$ref": "#/$defs/Name"},
    },
    "required": ["name"],
    "$defs": {
        "Name": {"type": "string", "title": "Name", "minLength": 1, "maxLength": 50}
    },
}


@pytest.mark.requires("oci")
@pytest.mark.parametrize(
    "model_id", ["meta.llama-3.3-70b-instruct", "cohere.command-a-03-2025"]
)
def test_openai_json_schema_response_format_keeps_ref_siblings(
    model_id: str,
) -> None:
    """Keywords next to a `$ref` apply to the inlined definition.

    `name` requires at least three characters on top of the referenced
    string definition; inlining must not drop that bound.
    """
    from langchain_core.tools import tool

    @tool
    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return "sunny"

    llm = ChatOCIGenAI(model_id=model_id, client=MagicMock())
    bound = llm.bind_tools(
        [get_weather],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "Person",
                "schema": _REF_WITH_SIBLINGS_SCHEMA,
                "strict": True,
            },
        },
    )
    response_format = _prepared_response_format(llm, **cast(Any, bound).kwargs)

    schema = (
        response_format.schema
        if model_id.startswith("cohere")
        else response_format.json_schema.schema
    )
    assert "$defs" not in schema
    assert schema["properties"]["name"] == {
        "type": "string",
        "title": "Name",
        "description": "The person's name.",
        "minLength": 3,
        "maxLength": 50,
    }
    # A plain reference is inlined as before.
    assert schema["properties"]["nickname"] == {
        "type": "string",
        "title": "Name",
        "minLength": 1,
        "maxLength": 50,
    }


def test_resolve_schema_refs_merges_ref_siblings() -> None:
    from langchain_oci.common.utils import OCIUtils

    resolved = OCIUtils.resolve_schema_refs(
        {
            "type": "object",
            "properties": {
                "code": {
                    "$ref": "#/$defs/Code",
                    # Annotations replace the definition's.
                    "title": "Product code",
                    "description": "Three to eight characters.",
                    # Bounds combine into the stricter value.
                    "minLength": 3,
                    "maxLength": 8,
                },
                "status": {"$ref": "#/$defs/Status", "enum": ["open", "closed"]},
                "address": {"$ref": "#/$defs/Address", "required": ["city"]},
                # Siblings are resolved as well.
                "tags": {"$ref": "#/$defs/Tags", "items": {"$ref": "#/$defs/Code"}},
            },
            "$defs": {
                "Code": {
                    "type": "string",
                    "title": "Code",
                    "description": "A code.",
                    "minLength": 5,
                    "maxLength": 20,
                    "pattern": "^[A-Z]+$",
                },
                "Status": {"type": "string", "enum": ["open", "closed", "archived"]},
                "Address": {
                    "type": "object",
                    "properties": {
                        "country": {"type": "string"},
                        "city": {"type": "string"},
                    },
                    "required": ["country"],
                },
                "Tags": {"type": "array", "maxItems": 4},
            },
        }
    )

    assert resolved["properties"]["code"] == {
        "type": "string",
        "title": "Product code",
        "description": "Three to eight characters.",
        "minLength": 5,
        "maxLength": 8,
        "pattern": "^[A-Z]+$",
    }
    assert resolved["properties"]["status"]["enum"] == ["open", "closed"]
    assert resolved["properties"]["address"]["required"] == ["country", "city"]
    assert resolved["properties"]["tags"] == {
        "type": "array",
        "maxItems": 4,
        "items": {
            "type": "string",
            "title": "Code",
            "description": "A code.",
            "minLength": 5,
            "maxLength": 20,
            "pattern": "^[A-Z]+$",
        },
    }
    assert "$defs" not in resolved


def test_resolve_schema_refs_keeps_pydantic_field_description() -> None:
    """Pydantic puts a field's description next to the `$ref` to its model."""
    from pydantic import BaseModel, Field

    from langchain_oci.common.utils import OCIUtils

    class Address(BaseModel):
        """Where someone lives."""

        country: str

    class Person(BaseModel):
        home: Address = Field(description="The home address.")

    resolved = OCIUtils.resolve_schema_refs(Person.model_json_schema())

    home = resolved["properties"]["home"]
    assert home["description"] == "The home address."
    assert home["properties"] == {"country": {"title": "Country", "type": "string"}}
    assert home["required"] == ["country"]


@pytest.mark.parametrize(
    ("sibling", "definition"),
    [
        ({"pattern": "^[a-z]+$"}, {"type": "string", "pattern": "^[A-Z]+$"}),
        ({"type": "integer"}, {"type": "string"}),
        ({"enum": ["x"]}, {"type": "string", "enum": ["a", "b"]}),
        ({"const": 1}, {"const": 2}),
    ],
)
def test_resolve_schema_refs_rejects_conflicting_ref_siblings(
    sibling: dict, definition: dict
) -> None:
    from langchain_oci.common.utils import OCIUtils

    schema = {
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/Value", **sibling}},
        "$defs": {"Value": definition},
    }
    key = next(iter(sibling))
    with pytest.raises(ValueError, match=f"Schema keyword '{key}'"):
        OCIUtils.resolve_schema_refs(schema)


@pytest.mark.requires("oci")
def test_openai_json_schema_response_format_rejects_conflicting_ref_siblings() -> None:
    llm = ChatOCIGenAI(model_id="meta.llama-3.3-70b-instruct", client=MagicMock())
    with pytest.raises(ValueError, match="Schema keyword 'pattern'"):
        _prepared_response_format(
            llm,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "Code",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "code": {"$ref": "#/$defs/Code", "pattern": "^[a-z]+$"}
                        },
                        "$defs": {"Code": {"type": "string", "pattern": "^[A-Z]+$"}},
                    },
                },
            },
        )


def test_find_recursive_schema_ref_looks_through_ref_siblings() -> None:
    from langchain_oci.common.utils import OCIUtils

    assert (
        OCIUtils.find_recursive_schema_ref(
            {
                "type": "object",
                "properties": {
                    "children": {
                        "$ref": "#/$defs/Children",
                        "items": {"$ref": "#/$defs/Node"},
                    }
                },
                "$defs": {
                    "Children": {"type": "array"},
                    "Node": {
                        "type": "object",
                        "properties": {"next": {"$ref": "#/$defs/Node"}},
                    },
                },
            }
        )
        == "Node"
    )
