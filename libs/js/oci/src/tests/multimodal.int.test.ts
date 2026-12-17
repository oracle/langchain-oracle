/* eslint-disable no-process-env */
import { HumanMessage } from "@langchain/core/messages";
import { expect, test } from "vitest";
import { z } from "zod";
import { OciGenAiGenericChat } from "../generic_chat.js";
import { OciGenAiNewClientAuthType } from "../types.js";

const compartmentId =
  process.env.OCI_GENAI_INTEGRATION_TESTS_COMPARTMENT_ID ??
  process.env.OCI_COMPARTMENT_ID;
const modelId =
  process.env.OCI_GENAI_INTEGRATION_TESTS_GENERIC_ON_DEMAND_MODEL_ID;

// Solid-color 64 x 64 PNGs generated locally; tests need no external URLs.
const redPng =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3IPanc8OLDQitxAAAAAElFTkSuQmCC";
const bluePng =
  "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAb0lEQVR4nO3PAQkAAAyEwO9feoshgnABdNvJ8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ2oPcf88OIhvJ6vAAAAAElFTkSuQmCC";

const cases = [
  [
    "image_url object",
    {
      type: "image_url",
      image_url: { url: `data:image/png;base64,${redPng}` },
    },
  ],
  [
    "image_url string",
    { type: "image_url", image_url: `data:image/png;base64,${redPng}` },
  ],
  ["image data", { type: "image", mimeType: "image/png", data: redPng }],
  ["image base64", { type: "image", mimeType: "image/png", base64: redPng }],
  [
    "image bytes",
    {
      type: "image",
      mimeType: "image/png",
      data: Buffer.from(redPng, "base64"),
    },
  ],
  [
    "media bytes",
    {
      type: "media",
      mime_type: "image/png",
      data: Buffer.from(redPng, "base64"),
    },
  ],
] as const;

const liveTest = test.skipIf(!compartmentId || !modelId);
const configFilePath = process.env.OCI_CONFIG_FILE;
const configProfile = process.env.OCI_CONFIG_PROFILE;
const newClientParams = {
  authType: OciGenAiNewClientAuthType.ConfigFile,
  regionId: process.env.OCI_REGION,
  serviceEndpoint: process.env.OCI_ENDPOINT,
  authParams:
    configFilePath || configProfile
      ? {
          clientConfigFilePath: configFilePath ?? "",
          clientProfile: configProfile ?? "DEFAULT",
        }
      : undefined,
};

liveTest(
  "Generic structured output extracts details from an image",
  async () => {
    const model = new OciGenAiGenericChat({
      compartmentId,
      onDemandModelId: modelId,
      maxRetries: 0,
      newClientParams,
    });
    try {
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
              text: "This is a product image of a solid color square card. Extract its product name, predominant color and a short description.",
            },
            { type: "image", url: `data:image/png;base64,${redPng}` },
          ],
        }),
      ]);
      expect(result.productName.length).toBeGreaterThan(0);
      expect(result.color).toMatch(/\bred\b/i);
      expect(result.description.length).toBeGreaterThan(0);
    } finally {
      await model.close();
    }
  }
);

liveTest.each(cases)(
  "Generic invoke recognizes an image using %s",
  async (_name, block) => {
    const model = new OciGenAiGenericChat({
      compartmentId,
      onDemandModelId: modelId,
      maxRetries: 0,
      newClientParams,
    });
    try {
      const response = await model.invoke(
        [
          new HumanMessage({
            content: [
              {
                type: "text",
                text: "What is the predominant color of this image? Answer with the color only.",
              },
              block,
            ],
          }),
        ],
        { requestParams: { maxTokens: 128 } }
      );
      expect(response.content).toEqual(expect.stringMatching(/\bred\b/i));
    } finally {
      await model.close();
    }
  }
);

liveTest("Generic stream recognizes image bytes", async () => {
  const model = new OciGenAiGenericChat({
    compartmentId,
    onDemandModelId: modelId,
    maxRetries: 0,
    newClientParams,
  });
  try {
    const stream = await model.stream(
      [
        new HumanMessage({
          content: [
            {
              type: "text",
              text: "What is the predominant color of this image? Answer with the color only.",
            },
            {
              type: "image",
              mimeType: "image/png",
              data: Buffer.from(redPng, "base64"),
            },
          ],
        }),
      ],
      { requestParams: { maxTokens: 128 } }
    );
    let text = "";
    for await (const chunk of stream) {
      expect(typeof chunk.content).toBe("string");
      text += chunk.content;
    }
    expect(text).toMatch(/\bred\b/i);
  } finally {
    await model.close();
  }
});

liveTest(
  "Generic invoke preserves mixed text and multiple images",
  async () => {
    const model = new OciGenAiGenericChat({
      compartmentId,
      onDemandModelId: modelId,
      maxRetries: 0,
      newClientParams,
    });
    try {
      const response = await model.invoke(
        [
          new HumanMessage({
            content: [
              {
                type: "text",
                text: "Identify the colors of these images in order. First image:",
              },
              {
                type: "image_url",
                image_url: { url: `data:image/png;base64,${redPng}` },
              },
              { type: "text", text: "Second image:" },
              {
                type: "image_url",
                image_url: { url: `data:image/png;base64,${bluePng}` },
              },
              {
                type: "text",
                text: "Answer with the two color names in image order.",
              },
            ],
          }),
        ],
        { requestParams: { maxTokens: 128 } }
      );
      expect(response.content).toEqual(
        expect.stringMatching(/\bred\b[\s\S]*\bblue\b/i)
      );
    } finally {
      await model.close();
    }
  }
);
