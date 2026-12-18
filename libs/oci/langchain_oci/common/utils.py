# Copyright (c) 2023 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/

"""Shared utility functions for langchain-oci."""

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Union

from langchain_core.messages import AIMessage, BaseMessage, ToolCall, ToolMessage
from langchain_core.utils.pydantic import is_basemodel_subclass

try:
    # Imported from its defining module: langchain-core 0.3.x (the floor for
    # Python 3.9) does not re-export UsageMetadata from langchain_core.messages,
    # and a failed import here would silently turn every usage helper below
    # into a no-op that returns None.
    from langchain_core.messages.ai import UsageMetadata
except ImportError:
    UsageMetadata = None  # type: ignore[assignment,misc,unused-ignore]


def is_sse_sentinel(data: Optional[str]) -> bool:
    """Return True for SSE frames that carry no JSON payload.

    The OCI GenAI streaming endpoint emits a terminal ``data: [DONE]`` frame
    for some models (seen live on ``meta.llama-3.3-70b-instruct`` and
    ``meta.llama-4-maverick-17b-128e-instruct-fp8`` in September 2026).
    Empty frames are treated the same way so keep-alives never reach
    ``json.loads``. Shared by the ``ChatOCIGenAI`` and ``OCIGenAI`` sync
    stream loops.
    """
    return data is None or data.strip() in ("", "[DONE]")


def _clean_token_details(details: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a token-details payload for ``UsageMetadata``.

    Keys are snake_cased (the SDK's ``to_dict`` already is; the streaming wire
    payload is camelCase) and ``None`` values are dropped: LangChain's
    ``input_token_details`` / ``output_token_details`` must hold ints, and
    ``langchain_core.messages.ai.add_usage`` (used by
    ``UsageMetadataCallbackHandler`` and when merging ``AIMessageChunk``s)
    raises ``ValueError`` on ``None``. OCI leaves unset detail fields as
    ``None`` (e.g. ``rejected_prediction_tokens`` on OpenAI responses).
    """
    return {
        re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower(): value
        for key, value in details.items()
        if value is not None
    }


class OCIUtils:
    """Utility functions for OCI Generative AI integration."""

    @staticmethod
    def is_pydantic_class(obj: Any) -> bool:
        """Check if an object is a Pydantic BaseModel subclass (v2 or v1)."""
        return isinstance(obj, type) and is_basemodel_subclass(obj)

    @staticmethod
    def content_to_text(content: Any) -> str:
        """Coerce message content (str or v1 list-of-blocks) to plain text.

        Joins ``text`` blocks in order. Non-text blocks (``reasoning``,
        ``tool_call``, ``tool_use``, ...) are transmitted through dedicated
        message/request fields, so they are skipped here rather than fatal.
        """
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            return "".join(parts)
        return str(content)

    @staticmethod
    def remove_signature_from_tool_description(name: str, description: str) -> str:
        """
        Remove the tool signature and Args section from a tool description.

        The signature is typically prefixed to the description and followed
        by an Args section.
        """
        description = re.sub(rf"^{name}\(.*?\) -(?:> \w+? -)? ", "", description)
        description = re.sub(r"(?s)(?:\n?\n\s*?)?Args:.*$", "", description)
        return description

    @staticmethod
    def convert_oci_tool_call_to_langchain(tool_call: Any) -> ToolCall:
        """Convert an OCI tool call to a LangChain ToolCall.

        Handles both GenericProvider (uses 'arguments' as JSON string) and
        CohereProvider (uses 'parameters' as dict) tool call formats.
        """
        # Determine if this is a Generic or Cohere tool call
        has_arguments = "arguments" in getattr(tool_call, "attribute_map", {})

        if has_arguments:
            # Generic provider: arguments is a JSON string
            try:
                parsed = json.loads(tool_call.arguments)

                # If the parsed result is a string, it means the JSON was escaped
                if isinstance(parsed, str):
                    try:
                        parsed = json.loads(parsed)
                    except json.JSONDecodeError:
                        pass
            except json.JSONDecodeError:
                # LLM returned malformed JSON - preserve raw string for debugging
                parsed = {"_raw_arguments": tool_call.arguments}
        else:
            # Cohere provider: parameters is already a dict
            parsed = tool_call.parameters

        # Get or generate tool call ID
        if "id" in getattr(tool_call, "attribute_map", {}) and tool_call.id:
            tool_id = tool_call.id
        else:
            tool_id = uuid.uuid4().hex

        return ToolCall(
            name=tool_call.name,
            args=parsed,
            id=tool_id,
        )

    # Keywords that annotate a schema without constraining it. When they sit
    # next to a ``$ref`` they describe the field, so they replace the ones the
    # referenced definition carries.
    _SCHEMA_ANNOTATION_KEYWORDS = frozenset(
        {
            "title",
            "description",
            "default",
            "examples",
            "deprecated",
            "readOnly",
            "writeOnly",
            "$comment",
        }
    )
    # Bounds that combine into the stricter of the two values.
    _SCHEMA_LOWER_BOUNDS = frozenset(
        {
            "minimum",
            "exclusiveMinimum",
            "minLength",
            "minItems",
            "minProperties",
            "minContains",
        }
    )
    _SCHEMA_UPPER_BOUNDS = frozenset(
        {
            "maximum",
            "exclusiveMaximum",
            "maxLength",
            "maxItems",
            "maxProperties",
            "maxContains",
        }
    )

    @staticmethod
    def merge_ref_siblings(
        resolved: Dict[str, Any], siblings: Dict[str, Any], ref: str
    ) -> Dict[str, Any]:
        """Apply the keywords found next to a ``$ref`` to its inlined definition.

        JSON Schema allows keywords alongside ``$ref``; both the referenced
        definition and the siblings apply. Annotations from the siblings
        replace the definition's. A bound set on both sides combines into the
        stricter value, ``required`` into the union and ``enum`` into the
        intersection. Any other keyword set differently on both sides cannot
        be expressed in one inlined schema and raises ``ValueError``.
        """
        merged = dict(resolved)
        for key, value in siblings.items():
            if key not in merged or merged[key] == value:
                merged[key] = value
                continue
            current = merged[key]
            if key in OCIUtils._SCHEMA_ANNOTATION_KEYWORDS:
                merged[key] = value
            elif key in OCIUtils._SCHEMA_LOWER_BOUNDS and OCIUtils._both_numbers(
                current, value
            ):
                merged[key] = max(current, value)
            elif key in OCIUtils._SCHEMA_UPPER_BOUNDS and OCIUtils._both_numbers(
                current, value
            ):
                merged[key] = min(current, value)
            elif key == "required" and OCIUtils._both_lists(current, value):
                merged[key] = list(current) + [v for v in value if v not in current]
            elif (
                key == "enum"
                and OCIUtils._both_lists(current, value)
                and any(v in value for v in current)
            ):
                merged[key] = [v for v in current if v in value]
            else:
                raise ValueError(
                    f"Schema keyword '{key}' is set to {value!r} next to "
                    f"'$ref': '{ref}' and to {current!r} in the referenced "
                    "definition. OCI Generative AI does not support '$ref', "
                    "and the two values cannot be combined into one inlined "
                    "schema. Move the keyword into the definition or drop it."
                )
        return merged

    @staticmethod
    def _both_numbers(a: Any, b: Any) -> bool:
        return all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, b)
        )

    @staticmethod
    def _both_lists(a: Any, b: Any) -> bool:
        return isinstance(a, list) and isinstance(b, list)

    @staticmethod
    def resolve_schema_refs(schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        OCI Generative AI doesn't support $ref and $defs, so we inline all references.

        Keywords next to a ``$ref`` (a field description, ``minLength``, ...)
        are kept and applied to the inlined definition; see
        :meth:`merge_ref_siblings` for how they combine. A recursive reference
        is replaced with a bare ``{"type": "object"}``.
        """
        defs = schema.get("$defs", {})  # OCI Generative AI doesn't support $defs
        resolving_stack: set[str] = set()

        def resolve(obj: Any) -> Any:
            if isinstance(obj, dict):
                if "$ref" in obj:
                    ref = obj["$ref"]
                    if ref.startswith("#/$defs/"):
                        key = ref.split("/")[-1]
                        if key in resolving_stack:
                            target: Dict[str, Any] = {"type": "object"}
                        else:
                            resolving_stack.add(key)
                            try:
                                target = resolve(defs.get(key, obj))
                            finally:
                                resolving_stack.discard(key)
                        siblings = {k: v for k, v in obj.items() if k != "$ref"}
                        if not siblings:
                            return target
                        return OCIUtils.merge_ref_siblings(
                            target, resolve(siblings), ref
                        )
                    return obj  # Cannot resolve $ref, return unchanged
                return {k: resolve(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [resolve(item) for item in obj]
            return obj

        resolved = resolve(schema)
        if isinstance(resolved, dict):
            resolved.pop("$defs", None)
        return resolved

    @staticmethod
    def find_recursive_schema_ref(schema: Dict[str, Any]) -> Optional[str]:
        """Return the name of a ``$defs`` entry that refers back to itself.

        Recursive references cannot be inlined: :meth:`resolve_schema_refs`
        replaces the repeat with a bare ``{"type": "object"}``, which drops
        every constraint below that point. Returns ``None`` when the schema
        has no recursive reference.
        """
        defs = schema.get("$defs", {})
        if not isinstance(defs, dict):
            return None
        resolving_stack: List[str] = []

        def find(obj: Any) -> Optional[str]:
            if isinstance(obj, dict):
                ref = obj.get("$ref")
                if isinstance(ref, str) and ref.startswith("#/$defs/"):
                    key = ref.split("/")[-1]
                    if key in resolving_stack:
                        return key
                    if key in defs:
                        resolving_stack.append(key)
                        try:
                            found = find(defs[key])
                        finally:
                            resolving_stack.pop()
                        if found is not None:
                            return found
                # Keywords next to a $ref apply as well, so look through them.
                for name, value in obj.items():
                    if name in ("$defs", "$ref"):
                        continue
                    found = find(value)
                    if found is not None:
                        return found
            elif isinstance(obj, list):
                for item in obj:
                    found = find(item)
                    if found is not None:
                        return found
            return None

        return find(schema)

    @staticmethod
    def resolve_anyof(obj: Any) -> Any:
        """Resolve Pydantic v2 ``anyOf`` patterns (from ``Optional[T]``).

        Pydantic v2 emits ``{"anyOf": [{"type": "integer"}, {"type": "null"}]}``
        for ``Optional[int]``.  OCI models don't understand ``anyOf``, so we
        pick the first non-null branch and merge any top-level metadata
        (description, default, enum, etc.) into it.
        """
        if isinstance(obj, dict):
            if "anyOf" in obj and "type" not in obj:
                non_null = [
                    t
                    for t in obj["anyOf"]
                    if not (isinstance(t, dict) and t.get("type") == "null")
                ]
                if non_null:
                    resolved = {**obj, **non_null[0]}
                    resolved.pop("anyOf", None)
                    return OCIUtils.resolve_anyof(resolved)
            return {k: OCIUtils.resolve_anyof(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [OCIUtils.resolve_anyof(item) for item in obj]
        return obj

    @staticmethod
    def overlay_schema_extras(
        schema: Dict[str, Any],
        args_schema: Union[type, Dict[str, Any]],
    ) -> None:
        """Overlay ``json_schema_extra`` constraints from ``args_schema`` onto a schema.

        ``tool_call_schema.model_json_schema()`` drops ``json_schema_extra`` (enum,
        format, pattern, etc.). This restores those constraints from the original
        ``args_schema`` field definitions for fields present in both.

        Mutates ``schema`` in place.
        """
        properties = schema.get("properties", {})
        if not properties:
            return
        fields = getattr(args_schema, "model_fields", {})
        for field_name, prop in properties.items():
            field_info = fields.get(field_name)
            if field_info is None:
                continue
            extras = getattr(field_info, "json_schema_extra", None)
            if extras and isinstance(extras, dict):
                prop.update(extras)

    @staticmethod
    def sanitize_schema(schema: Any) -> Any:
        """Recursively sanitize a schema for OCI tool compatibility.

        Strips JSON-Schema metadata keys (``title``, ``const``, ``x-*``,
        ``default: None``) that the OCI tool API doesn't accept, and
        normalises a couple of OpenAI/Pydantic conventions OCI doesn't
        understand (``type: any`` → ``object``, ``type: ["string","null"]``
        → ``"string"``, etc.).

        ``properties`` / ``$defs`` / ``definitions`` need special handling:
        their dict keys are *user-defined* names (field names, definition
        names), not JSON-Schema metadata. Without the exemption, a Pydantic
        model with a field literally called ``title`` (or ``const``, or any
        ``x-…`` prefix) would have that field silently dropped from the
        outgoing OCI tool definition — which leaves the LLM unable to fill
        it and causes a Pydantic ``ValidationError`` once the response is
        parsed back into the original model.
        """
        if isinstance(schema, list):
            return [OCIUtils.sanitize_schema(item) for item in schema]

        if not isinstance(schema, dict):
            return schema

        const_value = schema.get("const")
        sanitized: Dict[str, Any] = {}
        for key, value in schema.items():
            if key == "title":
                continue
            if key == "const":
                continue
            if isinstance(key, str) and key.startswith("x-"):
                continue
            if key == "default" and value is None:
                continue

            if key == "type":
                if value == "any":
                    sanitized[key] = "object"
                    continue
                if isinstance(value, list):
                    non_null_types = [item for item in value if item != "null"]
                    sanitized[key] = non_null_types[0] if non_null_types else "string"
                    continue

            # `properties`, `$defs`, and `definitions` are dicts whose keys
            # are user-defined names (field names, definition names) — not
            # JSON-Schema metadata. Recurse into each value as an independent
            # schema, but DON'T apply the metadata-key skips above to the
            # user-defined keys themselves.
            if key in ("properties", "$defs", "definitions") and isinstance(
                value, dict
            ):
                sanitized[key] = {
                    name: OCIUtils.sanitize_schema(sub_schema)
                    for name, sub_schema in value.items()
                }
                continue

            sanitized[key] = OCIUtils.sanitize_schema(value)

        if isinstance(const_value, str):
            sanitized["enum"] = [const_value]

        if sanitized.get("type") == "array" and "items" not in sanitized:
            sanitized["items"] = {"type": "object"}

        required = sanitized.get("required")
        properties = sanitized.get("properties")
        if "required" in sanitized:
            if isinstance(required, list) and isinstance(properties, dict):
                property_names = set(properties)
                sanitized["required"] = [
                    field
                    for field in required
                    if isinstance(field, str) and field in property_names
                ]
            elif not isinstance(required, list):
                sanitized["required"] = []

        return sanitized

    @staticmethod
    def create_usage_metadata(usage: Any) -> Optional[Any]:
        """
        Create UsageMetadata from OCI SDK usage object.

        Token details (``prompt_tokens_details`` / ``completion_tokens_details``)
        are included when present, with unset (``None``) fields dropped so the
        result can be summed with ``add_usage``; an all-``None`` details object
        is omitted entirely. :meth:`usage_metadata_from_dict` produces the same
        shape from the camelCase wire payload of streaming and async responses.

        Args:
            usage: OCI SDK usage object containing token counts and details

        Returns:
            UsageMetadata object with token usage information,
            or None if usage is not available.
        """
        if not usage or UsageMetadata is None:
            return None

        from oci.util import to_dict

        usage_kwargs: Dict[str, Any] = {
            "input_tokens": getattr(usage, "prompt_tokens", None) or 0,
            "output_tokens": getattr(usage, "completion_tokens", None) or 0,
            "total_tokens": getattr(usage, "total_tokens", None) or 0,
        }

        # Convert OCI SDK objects to dictionaries using built-in utility
        if (
            prompt_details := getattr(usage, "prompt_tokens_details", None)
        ) is not None:
            if cleaned := _clean_token_details(to_dict(prompt_details)):
                usage_kwargs["input_token_details"] = cleaned
        if (
            completion_details := getattr(usage, "completion_tokens_details", None)
        ) is not None:
            if cleaned := _clean_token_details(to_dict(completion_details)):
                usage_kwargs["output_token_details"] = cleaned

        return UsageMetadata(**usage_kwargs)  # type: ignore

    @staticmethod
    def usage_metadata_from_dict(usage: Optional[Dict[str, Any]]) -> Optional[Any]:
        """Create UsageMetadata from a raw OCI usage payload (camelCase wire dict).

        Counterpart of :meth:`create_usage_metadata` for the streaming and async
        paths, where OCI responses are JSON dicts rather than SDK objects::

            {
                "promptTokens": 14,
                "completionTokens": 2,
                "totalTokens": 16,
                "promptTokensDetails": {"cachedTokens": 0},
                "completionTokensDetails": {"reasoningTokens": 0},
            }

        Token details go through the same normalisation as
        :meth:`create_usage_metadata` (snake_case keys, ``None`` values
        dropped, empty details omitted) so streaming, async and non-streaming
        responses yield identical, summable ``usage_metadata``. A missing
        ``totalTokens`` falls back to the sum of the two counts, and a missing
        ``completionTokens`` counts as 0 (seen live on Gemini when the whole
        output budget went to reasoning).

        Args:
            usage: Payload with ``promptTokens``, ``completionTokens``,
                ``totalTokens`` and optional ``*TokensDetails`` sub-dicts.

        Returns:
            UsageMetadata with the token counts, or None if usage is not available.
        """
        if not usage or UsageMetadata is None:
            return None

        input_tokens = usage.get("promptTokens") or 0
        output_tokens = usage.get("completionTokens") or 0
        total_tokens = usage.get("totalTokens")
        usage_kwargs: Dict[str, Any] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": (
                total_tokens
                if total_tokens is not None
                else input_tokens + output_tokens
            ),
        }
        prompt_details = usage.get("promptTokensDetails")
        if isinstance(prompt_details, dict):
            if cleaned := _clean_token_details(prompt_details):
                usage_kwargs["input_token_details"] = cleaned
        completion_details = usage.get("completionTokensDetails")
        if isinstance(completion_details, dict):
            if cleaned := _clean_token_details(completion_details):
                usage_kwargs["output_token_details"] = cleaned

        return UsageMetadata(**usage_kwargs)  # type: ignore

    @staticmethod
    def flatten_parallel_tool_calls(
        messages: List[BaseMessage],
    ) -> List[BaseMessage]:
        """Flatten parallel tool calls into sequential AI->Tool pairs.

        Gemini models require each function call turn to have exactly one
        matching function response. When the model makes N parallel tool
        calls (one AIMessage with N tool_calls followed by N ToolMessages),
        this method splits them into N sequential (AIMessage, ToolMessage)
        pairs so each turn has a 1:1 call-to-response mapping.

        Non-Gemini models are unaffected — this is only called when needed.
        """
        result: List[BaseMessage] = []
        i = 0
        while i < len(messages):
            msg = messages[i]

            if isinstance(msg, AIMessage) and len(msg.tool_calls or []) > 1:
                tool_calls = msg.tool_calls

                # Collect consecutive ToolMessages following this AIMessage
                j = i + 1
                while j < len(messages) and isinstance(messages[j], ToolMessage):
                    j += 1
                tool_msgs = messages[i + 1 : j]

                # Map tool_call_id -> ToolMessage for correct pairing
                tool_msg_map = {
                    tm.tool_call_id: tm
                    for tm in tool_msgs
                    if isinstance(tm, ToolMessage)
                }

                # Create sequential AI -> Tool pairs
                for idx, tc in enumerate(tool_calls):
                    # First keeps original content; rest get placeholder
                    content = msg.content if idx == 0 else "."
                    if not content:
                        content = "."

                    synthetic_ai = AIMessage(
                        content=content,
                        tool_calls=[tc],
                    )
                    result.append(synthetic_ai)

                    # Add matching ToolMessage
                    tc_id = tc.get("id") or ""
                    matching = tool_msg_map.get(tc_id)
                    if matching:
                        result.append(matching)

                i = j  # Skip past processed ToolMessages
            else:
                result.append(msg)
                i += 1

        return result


# Prefix for custom endpoint OCIDs
CUSTOM_ENDPOINT_PREFIX = "ocid1.generativeaiendpoint"

# Mapping of JSON schema types to Python types
JSON_TO_PYTHON_TYPES = {
    "string": "str",
    "number": "float",
    "boolean": "bool",
    "integer": "int",
    "array": "List",
    "object": "Dict",
    "any": "any",
}
