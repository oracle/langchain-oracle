/* eslint-disable @typescript-eslint/no-explicit-any */
import { describe, expect, test, vi } from "vitest";
import { AIMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { models } from "oci-generativeaiinference";
import { z } from "zod";
import { OciGenAiGenericChat } from "../generic_chat.js";

const params = {
  compartmentId: "compartment",
  onDemandModelId: "model",
  maxRetries: 0,
};

describe("Generic multimodal input", () => {
  test("extracts structured output from an image message", async () => {
    const chat = vi.fn(async (_request: any) => ({
      chatResult: {
        chatResponse: {
          choices: [
            {
              message: {
                toolCalls: [
                  {
                    id: "call-product",
                    type: "FUNCTION",
                    name: "extract_product_details",
                    arguments: JSON.stringify({
                      productName: "Shoe",
                      color: "red",
                      description: "A red shoe",
                    }),
                  },
                ],
              },
            },
          ],
        },
      },
    }));
    const model = new OciGenAiGenericChat({
      ...params,
      client: { chat } as any,
    });
    const structured = model.withStructuredOutput(
      z.object({
        productName: z.string(),
        color: z.string(),
        description: z.string(),
      }),
      { name: "extract_product_details" }
    );
    const result = await structured.invoke([
      new HumanMessage({
        content: [
          {
            type: "text",
            text: "Extract product information from this image.",
          },
          { type: "image", url: "https://example.com/product.png" },
        ],
      }),
    ]);
    expect(result).toEqual({
      productName: "Shoe",
      color: "red",
      description: "A red shoe",
    });
    expect(chat).toHaveBeenCalledOnce();
    expect(chat.mock.calls[0][0].chatDetails.chatRequest).toMatchObject({
      messages: [
        {
          role: "USER",
          content: [
            {
              type: "TEXT",
              text: "Extract product information from this image.",
            },
            {
              type: "IMAGE",
              imageUrl: { url: "https://example.com/product.png" },
            },
          ],
        },
      ],
      tools: [
        {
          type: "FUNCTION",
          name: "extract_product_details",
          parameters: {
            required: expect.arrayContaining([
              "productName",
              "color",
              "description",
            ]),
          },
        },
      ],
      toolChoice: { type: "FUNCTION", name: "extract_product_details" },
    });
  });

  test.each([
    [
      { type: "image_url", image_url: { url: "https://example.com/a.png" } },
      { type: "IMAGE", imageUrl: { url: "https://example.com/a.png" } },
    ],
    [
      { type: "image_url", image_url: "data:image/png;base64,YQ==" },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      {
        type: "document_url",
        document_url: { url: "data:application/pdf;base64,YQ==" },
      },
      {
        type: "DOCUMENT",
        documentUrl: { url: "data:application/pdf;base64,YQ==" },
      },
    ],
    [
      { type: "document", document: { url: "doc" } },
      { type: "DOCUMENT", documentUrl: { url: "doc" } },
    ],
    [
      { type: "file", url: "doc" },
      { type: "DOCUMENT", documentUrl: { url: "doc" } },
    ],
    [
      { type: "video_url", video_url: { url: "video" } },
      { type: "VIDEO", videoUrl: { url: "video" } },
    ],
    [
      { type: "video", video: { url: "video" } },
      { type: "VIDEO", videoUrl: { url: "video" } },
    ],
    [
      { type: "audio_url", audio_url: { url: "audio" } },
      { type: "AUDIO", audioUrl: { url: "audio" } },
    ],
    [
      { type: "audio", audio: { url: "audio" } },
      { type: "AUDIO", audioUrl: { url: "audio" } },
    ],
    [
      { type: "media", mime_type: "application/pdf", data: "YQ==" },
      {
        type: "DOCUMENT",
        documentUrl: { url: "data:application/pdf;base64,YQ==" },
      },
    ],
    [
      { type: "media", mime_type: "video/mp4", data: "YQ==" },
      { type: "VIDEO", videoUrl: { url: "data:video/mp4;base64,YQ==" } },
    ],
    [
      { type: "media", mime_type: "audio/wav", data: "YQ==" },
      { type: "AUDIO", audioUrl: { url: "data:audio/wav;base64,YQ==" } },
    ],
    [
      { type: "media", mime_type: "image/png", data: "YQ==" },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      { type: "image", mimeType: "image/png", data: new Uint8Array([97]) },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      { type: "image", base64: "YQ==", mimeType: "image/png" },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      { type: "image", url: "https://example.com/a.png" },
      { type: "IMAGE", imageUrl: { url: "https://example.com/a.png" } },
    ],
    [
      {
        type: "image",
        url: "https://example.com/a.png",
        image: { description: "image" },
      },
      { type: "IMAGE", imageUrl: { url: "https://example.com/a.png" } },
    ],
    [
      {
        type: "image",
        data: "data:image/png;base64,YQ==",
        mimeType: "image/png",
      },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      { type: "media", data: new Uint8Array([97]), mimeType: "image/png" },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      {
        type: "image",
        data: Buffer.from([0, 97, 0]).subarray(1, 2),
        mimeType: "image/png",
      },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      {
        type: "file",
        file: {
          filename: "report.pdf",
          file_data: "data:application/pdf;base64,YQ==",
        },
      },
      {
        type: "DOCUMENT",
        documentUrl: { url: "data:application/pdf;base64,YQ==" },
      },
    ],
    [
      {
        type: "file",
        file: { file_data: "YQ==", mimeType: "application/pdf" },
      },
      {
        type: "DOCUMENT",
        documentUrl: { url: "data:application/pdf;base64,YQ==" },
      },
    ],
    [
      { type: "image_url", image_url: { url: "image", detail: "auto" } },
      { type: "IMAGE", imageUrl: { url: "image" } },
    ],
  ])("converts and serializes %j", (block, expected) => {
    const message = new HumanMessage({
      content: [
        { type: "text", text: "Look" },
        block,
        { type: "text", text: "again" },
      ],
    });
    const request = new OciGenAiGenericChat(params)._prepareRequest(
      [message],
      {},
      false
    ) as models.GenericChatRequest;
    expect(request.messages?.[0].content).toEqual([
      { type: "TEXT", text: "Look" },
      expected,
      { type: "TEXT", text: "again" },
    ]);
    const serialized = models.GenericChatRequest.getJsonObj(
      request
    ) as models.GenericChatRequest;
    expect(serialized.messages?.[0].content).toEqual([
      { type: "TEXT", text: "Look" },
      expected,
      { type: "TEXT", text: "again" },
    ]);
  });

  test.each([
    { type: "image_url", image_url: {} },
    { type: "video", video: {} },
    { type: "audio_url", audio_url: { url: "" } },
    { type: "file" },
    { type: "media", mime_type: "image/png" },
    { type: "media", mime_type: "application/zip", data: "YQ==" },
    { type: "image", data: "YQ==" },
    { type: "text", text: 1 },
    { type: "unsupported" },
    { type: "image_url", image_url: { url: "image", detail: "high" } },
    { type: "image_url", image_url: { url: "image", detail: "low" } },
    { type: "file", file: { file_data: "YQ==" } },
    { type: "media", mimeType: "image/png", data: new Uint8Array(0) },
  ])("rejects malformed or unsupported blocks %j", (block) => {
    expect(() => OciGenAiGenericChat._convertContent([block])).toThrow();
  });

  test("keeps the existing single text content part for text-only messages", () => {
    expect(
      OciGenAiGenericChat._convertContent([
        { type: "text", text: "Hello " },
        { type: "text", text: "world" },
      ])
    ).toEqual([{ type: "TEXT", text: "Hello world" }]);
  });

  test("serializes consecutive text parts in mixed media without changing their order", () => {
    const message = new HumanMessage({
      content: [
        { type: "text", text: "First " },
        { type: "text", text: "second" },
        { type: "image", url: "image" },
        { type: "text", text: "third" },
      ],
    });
    const request = new OciGenAiGenericChat(params)._prepareRequest(
      [message],
      {},
      false
    ) as models.GenericChatRequest;
    const serialized = models.GenericChatRequest.getJsonObj(
      request
    ) as models.GenericChatRequest;
    expect(serialized.messages?.[0].content).toEqual([
      { type: "TEXT", text: "First " },
      { type: "TEXT", text: "second" },
      { type: "IMAGE", imageUrl: { url: "image" } },
      { type: "TEXT", text: "third" },
    ]);
  });

  test("preserves assistant media with tool calls and omits empty tool-call text", () => {
    const toolCalls = [{ id: "call-1", name: "tool", args: {} }];
    const empty = new AIMessage({ content: "", tool_calls: toolCalls });
    const image = new AIMessage({
      content: [{ type: "image", url: "image" }],
      tool_calls: toolCalls,
    });
    expect(
      OciGenAiGenericChat._convertBaseMessageToGenericMessage(empty)
    ).not.toHaveProperty("content");
    expect(
      OciGenAiGenericChat._convertBaseMessageToGenericMessage(image)
    ).toMatchObject({
      content: [{ type: "IMAGE", imageUrl: { url: "image" } }],
      toolCalls: [{ id: "call-1" }],
    });
  });

  test("accepts an empty assistant content array with tool calls and preserves the tool result", () => {
    const assistant = new AIMessage({
      content: [],
      tool_calls: [
        { id: "call_1", name: "get_weather", args: { location: "Mumbai" } },
      ],
    });
    const request = new OciGenAiGenericChat(params)._prepareRequest(
      [assistant, new ToolMessage("sunny", "call_1")],
      {},
      false
    ) as models.GenericChatRequest;
    expect(request.messages).toEqual([
      {
        role: "ASSISTANT",
        toolCalls: [
          {
            id: "call_1",
            type: "FUNCTION",
            name: "get_weather",
            arguments: '{"location":"Mumbai"}',
          },
        ],
      },
      {
        role: "TOOL",
        toolCallId: "call_1",
        content: [{ type: "TEXT", text: "sunny" }],
      },
    ]);
  });

  test("continues to reject empty content arrays without assistant tool calls", () => {
    for (const message of [
      new HumanMessage({ content: [] }),
      new AIMessage({ content: [] }),
    ]) {
      expect(() =>
        new OciGenAiGenericChat(params)._prepareRequest([message], {}, false)
      ).toThrow("Unsupported message content");
    }
  });

  test.each([
    ["image_url", "image_url", "IMAGE", "imageUrl"],
    ["document_url", "document_url", "DOCUMENT", "documentUrl"],
    ["video_url", "video_url", "VIDEO", "videoUrl"],
    ["audio_url", "audio_url", "AUDIO", "audioUrl"],
  ])(
    "validates %s detail against the SDK's AUTO-only contract",
    (type, field, ociType, ociField) => {
      expect(
        OciGenAiGenericChat._convertContent([
          { type, [field]: { url: "url", detail: "auto" } },
        ])
      ).toEqual([{ type: ociType, [ociField]: { url: "url" } }]);
      expect(() =>
        OciGenAiGenericChat._convertContent([
          { type, [field]: { url: "url", detail: "high" } },
        ])
      ).toThrow(/Unsupported OCI .* detail/);
      expect(() =>
        OciGenAiGenericChat._convertContent([
          { type, detail: "low", [field]: { url: "url" } },
        ])
      ).toThrow(/Unsupported OCI .* detail/);
    }
  );

  test("passes MIME and media-kind mismatches to OCI for validation", () => {
    expect(
      OciGenAiGenericChat._convertContent([
        { type: "image", base64: "cGRm", mimeType: "application/pdf" },
      ])
    ).toEqual([
      { type: "IMAGE", imageUrl: { url: "data:application/pdf;base64,cGRm" } },
    ]);
    expect(
      OciGenAiGenericChat._convertContent([
        { type: "image", url: "data:application/pdf;base64,cGRm" },
      ])
    ).toEqual([
      { type: "IMAGE", imageUrl: { url: "data:application/pdf;base64,cGRm" } },
    ]);
  });

  test("preserves string text items around media", () => {
    expect(
      OciGenAiGenericChat._convertContent([
        "before",
        { type: "image", url: "image" },
        "after",
      ] as any)
    ).toEqual([
      { type: "TEXT", text: "before" },
      { type: "IMAGE", imageUrl: { url: "image" } },
      { type: "TEXT", text: "after" },
    ]);
  });

  test.each([null, 42, {}, { type: 42 }])(
    "rejects invalid content array item %j",
    (item) => {
      expect(() => OciGenAiGenericChat._convertContent([item] as any)).toThrow(
        "Unsupported message content"
      );
    }
  );

  test("requires a MIME type for generic media", () => {
    expect(() =>
      OciGenAiGenericChat._convertContent([{ type: "media", data: "YQ==" }])
    ).toThrow("Media content must have a MIME type");
  });

  test.each([
    [
      "image",
      { type: "image", data: "YQ==", mimeType: "image/png" },
      { type: "IMAGE", imageUrl: { url: "data:image/png;base64,YQ==" } },
    ],
    [
      "document",
      { type: "file", file: { file_data: "data:application/pdf;base64,YQ==" } },
      {
        type: "DOCUMENT",
        documentUrl: { url: "data:application/pdf;base64,YQ==" },
      },
    ],
    [
      "video",
      { type: "media", data: "YQ==", mime_type: "video/mp4" },
      { type: "VIDEO", videoUrl: { url: "data:video/mp4;base64,YQ==" } },
    ],
    [
      "audio",
      { type: "audio_url", audio_url: { url: "data:audio/wav;base64,YQ==" } },
      { type: "AUDIO", audioUrl: { url: "data:audio/wav;base64,YQ==" } },
    ],
  ])(
    "invoke and stream send %s content through the SDK boundary",
    async (_kind, block, expected) => {
      for (const streaming of [false, true]) {
        const chat = vi.fn(async (_request: any) =>
          streaming
            ? new ReadableStream({
                start(controller) {
                  controller.enqueue(
                    new TextEncoder().encode(
                      'data: {"message":{"content":[{"type":"TEXT","text":"ok"}]}}\n\n'
                    )
                  );
                  controller.close();
                },
              })
            : {
                chatResult: {
                  chatResponse: {
                    choices: [
                      { message: { content: [{ type: "TEXT", text: "ok" }] } },
                    ],
                  },
                },
              }
        );
        const model = new OciGenAiGenericChat({
          ...params,
          client: { chat } as any,
        });
        const messages = [
          new HumanMessage({
            content: [{ type: "text", text: "Inspect" }, block],
          }),
        ];
        if (streaming) {
          const chunks = [];
          for await (const chunk of await model.stream(messages))
            chunks.push(chunk.content);
          expect(chunks).toEqual(["ok"]);
        } else {
          expect((await model.invoke(messages)).content).toBe("ok");
        }
        const request = chat.mock.calls[0][0].chatDetails
          .chatRequest as models.GenericChatRequest;
        expect(request.isStream).toBe(streaming);
        const wire = models.GenericChatRequest.getJsonObj(
          request
        ) as models.GenericChatRequest;
        expect(wire.messages?.[0].content).toEqual([
          { type: "TEXT", text: "Inspect" },
          expected,
        ]);
      }
    }
  );

  test.each([false, true])(
    "rejects invalid media before calling OCI in streaming mode %s",
    async (streaming) => {
      const chat = vi.fn();
      const model = new OciGenAiGenericChat({
        ...params,
        client: { chat } as any,
      });
      const messages = [
        new HumanMessage({ content: [{ type: "video_url", video_url: {} }] }),
      ];
      if (streaming) {
        await expect(async () => {
          for await (const _chunk of await model.stream(messages)) {
            /* consume stream */
          }
        }).rejects.toThrow("video_url content must have a non-empty URL");
      } else {
        await expect(model.invoke(messages)).rejects.toThrow(
          "video_url content must have a non-empty URL"
        );
      }
      expect(chat).not.toHaveBeenCalled();
    }
  );

  test.each([false, true])(
    "sends multimodal input through %s streaming mode",
    async (streaming) => {
      const chat = vi.fn(async (_request: any) =>
        streaming
          ? new ReadableStream({
              start(controller) {
                controller.enqueue(
                  new TextEncoder().encode(
                    'data: {"message":{"content":[{"type":"TEXT","text":"ok"}]}}\n\n'
                  )
                );
                controller.close();
              },
            })
          : {
              chatResult: {
                chatResponse: {
                  choices: [
                    { message: { content: [{ type: "TEXT", text: "ok" }] } },
                  ],
                },
              },
            }
      );
      const model = new OciGenAiGenericChat({
        ...params,
        client: { chat } as any,
      });
      const input = [
        new HumanMessage({
          content: [
            { type: "text", text: "Describe" },
            {
              type: "image_url",
              image_url: { url: "data:image/png;base64,YQ==" },
            },
          ],
        }),
      ];
      if (streaming) {
        const chunks = [];
        for await (const chunk of await model.stream(input))
          chunks.push(chunk.content);
        expect(chunks).toEqual(["ok"]);
      } else {
        expect((await model.invoke(input)).content).toBe("ok");
      }
      expect(chat).toHaveBeenCalledOnce();
      expect(chat.mock.calls[0][0].chatDetails.chatRequest).toMatchObject({
        isStream: streaming,
        messages: [
          {
            content: [
              { type: "TEXT", text: "Describe" },
              {
                type: "IMAGE",
                imageUrl: { url: "data:image/png;base64,YQ==" },
              },
            ],
          },
        ],
      });
    }
  );
});
