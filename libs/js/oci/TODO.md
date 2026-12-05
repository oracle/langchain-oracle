# OCI Generative AI integration roadmap

This package provides `invoke()` and `stream()` support for OCI Generative AI,
including multimodal input for Generic chat. The following work is tracked as
follow-up scope.

## Priority follow-ups

- [ ] Return provider response metadata and token usage consistently for both
  non-streaming and streaming responses. Preserve finish reasons for every
  supported model family.
- [ ] Add Cohere V1 tool-result round trips. Generic chat supports LangChain
  tool calls and `ToolMessage`; Cohere V1 needs a dedicated adapter because its
  tool calls have no provider-generated call IDs and its request shape separates
  the current human message from tool results.
- [ ] Support generated image, audio, video, and other non-text response content
  as structured LangChain message blocks in `invoke()` and `stream()`, where
  supported by the OCI model and API. Define handling for mixed text/media
  output and streamed media, and add unit and authenticated integration tests.
- [ ] Extend `OciGenAiEmbeddings` from its text-only MVP to OCI Embed v4
  multimodal `embedContents` inputs and embedding-type output variants.
- [ ] Add OCI Cohere V2 API support. `OciGenAiCohereChat` currently uses the
  legacy Cohere V1 API format only.

## Ongoing quality work

- [ ] Expand authenticated integration coverage across supported OCI regions,
  model families, serving modes, and authentication providers.
- [ ] Document feature support and model/API compatibility in a matrix as V2,
  tools, multimodal input, and embeddings are added.

## Completed reliability baseline

- [x] Support Generic multimodal input for `invoke()` and `stream()` where the
  selected OCI model/API accepts the media.
- [x] Use `BaseChatModel` and return `ChatResult`/`AIMessage` values with OCI
  usage and response metadata.
- [x] Support Generic tool binding, tool-call responses, and `ToolMessage`
  request conversion. This also enables LangChain's standard structured-output
  flow for Generic models.
- [x] Parse SSE events independently when a network chunk contains multiple
  events; retain incomplete event data for the next chunk.
- [x] Decode streaming bytes with `TextDecoder` streaming mode so split UTF-8
  sequences are preserved.
- [x] Keep streamed and non-streamed generic text assembly consistent.
- [x] Require the final Cohere V1 input message to be human, preserving the
  preceding history order.
- [x] Support configuration-file, instance-principal, resource-principal,
  session, and custom OCI authentication providers.
- [x] Run the package unit tests, lint, format check, and build in CI.
- [x] Add text-only `OciGenAiEmbeddings` with on-demand and dedicated serving,
  batching, unit coverage, and opt-in authenticated integration coverage.
