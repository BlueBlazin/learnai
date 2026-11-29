import { describe, expect, it } from "vitest";
import { interactiveName, remarkProse } from "./remark-prose";

const text = (value: string) => ({ type: "text", value });
const paragraph = (...children: unknown[]) => ({ type: "paragraph", children });

describe("remarkProse", () => {
  it("turns a marked blockquote into a callout and strips the marker", () => {
    const tree = {
      type: "root",
      children: [{ type: "blockquote", children: [paragraph(text("[!WARNING]\nMind the scale."))] }],
    };
    remarkProse()(tree);
    const quote = tree.children[0] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { children: { value: string }[] }[];
    };
    expect(quote.data?.hName).toBe("aside");
    expect(quote.data?.hProperties?.["data-kind"]).toBe("warning");
    expect(quote.children[0]?.children[0]?.value).toBe("Mind the scale.");
  });

  it("leaves ordinary quotations alone", () => {
    const tree = {
      type: "root",
      children: [{ type: "blockquote", children: [paragraph(text("Just a quote."))] }],
    };
    remarkProse()(tree);
    expect((tree.children[0] as { data?: unknown }).data).toBeUndefined();
  });

  it("turns a lone image into a numbered figure, and marks an interactive one by name", () => {
    const image = (url: string, alt: string) => ({ type: "image", url, alt });
    const tree = {
      type: "root",
      children: [
        paragraph(image("assets/mask.svg", "The mask.")),
        paragraph(text("See "), image("interactive:sampler-order", "inline"), text(".")),
        paragraph(image("interactive:sampler-order", "Ten tokens.")),
        paragraph(image("interactive:", "No name.")),
      ],
    };
    remarkProse()(tree);
    const data = tree.children.map(
      (node) => (node as { data?: { hName?: string; hProperties?: Record<string, unknown> } }).data,
    );
    expect(data[0]?.hName).toBe("figure");
    expect(data[0]?.hProperties).toEqual({
      "data-src": "assets/mask.svg",
      "data-number": 1,
      "data-alt": "The mask.",
      "data-caption": "The mask.",
    });
    // An image inside a sentence is not a figure, whatever its URL.
    expect(data[1]).toBeUndefined();
    expect(data[2]?.hProperties).toEqual({
      "data-src": "interactive:sampler-order",
      "data-number": 2,
      "data-alt": "Ten tokens.",
      "data-caption": "Ten tokens.",
      "data-interactive": "sampler-order",
    });
    expect(data[3]?.hProperties?.["data-interactive"]).toBe("");
    expect(data[3]?.hProperties?.["data-number"]).toBe(3);
  });

  it("reads the name of an interactive figure from its URL", () => {
    expect(interactiveName("interactive:sampler-order")).toBe("sampler-order");
    expect(interactiveName("assets/interactive:x.svg")).toBeNull();
    expect(interactiveName("https://example.com/interactive:x")).toBeNull();
  });

  it("binds punctuation to preceding inline math exactly once", () => {
    const tree = {
      type: "root",
      children: [
        paragraph(
          { type: "inlineMath", value: "d_v" },
          text(", it computes"),
          { type: "inlineMath", value: "x" },
          text(" and more"),
        ),
      ],
    };
    remarkProse()(tree);
    remarkProse()(tree);
    const children = (
      tree.children[0] as { children: { type: string; value?: string; children?: { value?: string }[] }[] }
    ).children;
    expect(children.map((c) => c.type)).toEqual(["mathWithPunctuation", "text", "inlineMath", "text"]);
    expect(children[0]?.children?.[1]?.value).toBe(",");
    expect(children[1]?.value).toBe(" it computes");
  });

  it("turns [!FRAMEWORK ...] blockquotes into framework divs and drops empty header paragraphs", () => {
    const tree = {
      type: "root",
      children: [
        {
          type: "blockquote",
          children: [paragraph(text("[!FRAMEWORK jax,mlx]")), { type: "list", children: [] }],
        },
        {
          type: "blockquote",
          children: [paragraph(text("[!FRAMEWORK torch]\nUse expand."))],
        },
      ],
    };
    remarkProse()(tree);
    const first = tree.children[0] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { type: string }[];
    };
    const second = tree.children[1] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { type: string; children: { value: string }[] }[];
    };
    expect(first.data?.hName).toBe("div");
    expect(first.data?.hProperties?.["data-frameworks"]).toBe("jax,mlx");
    expect(first.children.map((c) => c.type)).toEqual(["list"]);
    expect(second.data?.hProperties?.["data-frameworks"]).toBe("torch");
    expect(second.children[0]?.children[0]?.value).toBe("Use expand.");
  });

  it("turns [!WORKED ...] blockquotes into worked example divs with default or custom titles", () => {
    const tree = {
      type: "root",
      children: [
        {
          type: "blockquote",
          children: [
            paragraph(text("[!WORKED Worked micro-example: expanding a 2D index]\nStep 1.")),
            paragraph(text("Step 2.")),
          ],
        },
        {
          type: "blockquote",
          children: [paragraph(text("[!WORKED]\nOnly body."))],
        },
      ],
    };
    remarkProse()(tree);
    const custom = tree.children[0] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { children: { value: string }[] }[];
    };
    const fallback = tree.children[1] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { children: { value: string }[] }[];
    };
    expect(custom.data?.hName).toBe("div");
    expect(custom.data?.hProperties?.["data-title"]).toBe("Worked micro-example: expanding a 2D index");
    expect(custom.children).toHaveLength(2);
    expect(custom.children[0]?.children[0]?.value).toBe("Step 1.");
    expect(fallback.data?.hProperties?.["data-title"]).toBe("Worked example");
    expect(fallback.children[0]?.children[0]?.value).toBe("Only body.");
  });

  it("turns [!CHECK ...] blockquotes into intuition checks, preserving inline code, brackets, and math", () => {
    const tree = {
      type: "root",
      children: [
        {
          type: "blockquote",
          children: [
            paragraph(
              text("[!CHECK If "),
              { type: "inlineCode", value: "counts = [0, 0]" },
              text(" and "),
              { type: "inlineMath", value: "s = \\max_j |x_j|" },
              text(", what is "),
              { type: "inlineCode", value: "counts[0]" },
              text("?]\n"),
              { type: "inlineCode", value: "1" },
              text(", not 2."),
            ),
          ],
        },
      ],
    };
    remarkProse()(tree);
    const check = tree.children[0] as {
      data?: { hName?: string; hProperties?: Record<string, unknown> };
      children: { children: { type: string; value: string }[] }[];
    };
    expect(check.data?.hName).toBe("div");
    expect(check.data?.hProperties?.["data-question"]).toBe(
      "If `counts = [0, 0]` and $s = \\max_j |x_j|$, what is `counts[0]`?",
    );
    expect(check.children[0]?.children).toEqual([
      { type: "inlineCode", value: "1" },
      { type: "text", value: ", not 2." },
    ]);
  });
});
