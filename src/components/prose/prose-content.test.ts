import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Framework } from "@/lib/api";
import { ProseContent, type ProseProps } from "./prose-content";

const render = (markdown: string, framework?: Framework | null) =>
  renderToStaticMarkup(createElement(ProseContent, { framework } as ProseProps, markdown));

const SAMPLE = `
Implement \`softmax\` for a vector $x \\in \\mathbb{R}^n$:

$$\\operatorname{softmax}(x)_i = \\frac{e^{x_i}}{\\sum_{j=1}^{n} e^{x_j}}.$$

- Shift by $c$, then by $m = \\max_j x_j$; the largest term is $e^0 = 1$.
  - Nested: for $d_v$, it computes $x$ (and $y$), then $z$.

> [!WARNING]
> With $x_i = 1000$, \`exp\` overflows.

| input | output |
|---|---|
| $[1, 2, 3]$, | $0.09$. |

\`\`\`python
def softmax(x, axis=-1): ...
\`\`\`
`;

describe("ProseContent", () => {
  it("renders math, callouts, tables, and code, binding punctuation to inline math", () => {
    const html = render(SAMPLE);
    expect(html).toContain('class="katex"');
    expect(html).not.toContain("katex-error");
    expect(html).toContain('data-kind="warning"');
    expect(html).toContain("<table>");
    expect(html).toContain("code-block");
    expect(html.match(/math-nowrap/g)?.length).toBeGreaterThanOrEqual(5);
  });

  it("turns an image on its own line into a numbered figure with a typeset caption", () => {
    const html = render(
      [
        "Before.",
        "![The pair $(x_0, x_1)$ turns by *one* radian.](assets/rotation.svg)",
        "An inline ![mark](assets/mark.png) stays inline.",
        "![Second figure](https://example.com/plot.png)",
      ].join("\n\n"),
    );
    expect(html.match(/<figure class="figure">/g)?.length).toBe(2);
    // Numbered in document order; the caption keeps its math and emphasis.
    expect(html).toMatch(/Figure 1\.<\/span> The pair <span class="katex">.*<em>one<\/em> radian\./);
    expect(html).toContain("Figure 2.</span> Second figure");
    // Without a problem to resolve against, an asset is named, not requested.
    expect(html).toContain("This figure belongs to a problem");
    expect(html).not.toContain('src="assets/rotation.svg"');
    // The plain-text alternative has no markup in it.
    expect(html).toContain('<img src="https://example.com/plot.png" alt="Second figure"/>');
    expect(html).toContain('<p>An inline <img src="assets/mark.png" alt="mark"/> stays inline.</p>');
  });

  it("draws interactive figures from the registry, numbered with the others", () => {
    const html = render(
      [
        "![Ten tokens under $k$.](interactive:sampler-order)",
        "![Never built.](interactive:no-such-figure)",
        "![A plot](https://example.com/plot.png)",
      ].join("\n\n"),
    );
    expect(html.match(/<figure class="figure">/g)?.length).toBe(3);
    expect(html).toMatch(/Figure 1\.<\/span> Ten tokens under <span class="katex">/);
    expect(html).toContain("There is no interactive figure named <code>no-such-figure</code>.");
    expect(html).toContain("Figure 2.</span> Never built.");
    expect(html).toContain("Figure 3.</span> A plot");
    // The name is never treated as a URL to load.
    expect(html).not.toContain('src="interactive:');
  });

  it("renders the same document repeatedly without growing the tree", () => {
    const first = render(SAMPLE);
    for (let i = 0; i < 5; i++) expect(render(SAMPLE)).toBe(first);
  });

  it("filters [!FRAMEWORK ...] blocks by active framework and shows all labeled when unset", () => {
    const doc = [
      "> [!FRAMEWORK torch]",
      "> - Use `torch.expand`.",
      "",
      "> [!FRAMEWORK jax,mlx]",
      "> - Use `broadcast_to`.",
    ].join("\n");

    const torchHtml = render(doc, "torch");
    expect(torchHtml).toContain("torch.expand");
    expect(torchHtml).toContain("PyTorch");
    expect(torchHtml).not.toContain("broadcast_to");

    const mlxHtml = render(doc, "mlx");
    expect(mlxHtml).toContain("broadcast_to");
    expect(mlxHtml).toContain("JAX / MLX");
    expect(mlxHtml).not.toContain("torch.expand");

    const allHtml = render(doc);
    expect(allHtml).toContain("torch.expand");
    expect(allHtml).toContain("broadcast_to");
    expect(allHtml).toContain("PyTorch");
    expect(allHtml).toContain("JAX / MLX");
  });

  it("renders [!WORKED ...] as a collapsible disclosure closed by default", () => {
    const doc = [
      "> [!WORKED Worked micro-example: expanding a `2D` index]",
      "> First paragraph with $n = 3$.",
      ">",
      "> ```python",
      "> x = arange(3)",
      "> ```",
    ].join("\n");

    const html = render(doc);
    expect(html).toContain('class="prose-worked"');
    expect(html).toContain("Worked micro-example: expanding a <code>2D</code> index");
    expect(html).toContain('aria-expanded="false"');
  });

  it("renders [!CHECK ...] with inline code, brackets, and math in the question and a reveal trigger", () => {
    const doc = [
      "> [!CHECK If `counts = [0, 0]` and scale $s = \\max_j |x_j|$, what does `counts[0]` hold?]",
      "> `1`, not `2`.",
    ].join("\n");

    const html = render(doc);
    expect(html).toContain('class="prose-check"');
    expect(html).toContain("Check your intuition");
    expect(html).toContain("<code>counts = [0, 0]</code>");
    expect(html).toContain("<code>counts[0]</code>");
    expect(html).toContain('class="katex"');
    expect(html).toContain("Reveal answer");
    expect(html).toContain('aria-expanded="false"');
  });

  it("hides [!WORKED ...] and [!CHECK ...] scaffolds when hideScaffolds is true", () => {
    const doc = [
      "Spec paragraph.",
      "",
      "> [!WORKED Tiny example]",
      "> Walkthrough body.",
      "",
      "> [!CHECK Quick check?]",
      "> Answer body.",
    ].join("\n");

    const hidden = renderToStaticMarkup(
      createElement(ProseContent, { framework: "torch", hideScaffolds: true } as ProseProps, doc),
    );
    expect(hidden).toContain("Spec paragraph.");
    expect(hidden).not.toContain("prose-worked");
    expect(hidden).not.toContain("prose-check");
    expect(hidden).not.toContain("Walkthrough body.");
    expect(hidden).not.toContain("Answer body.");
  });

  it("renders every shipped primer and upgraded statement cleanly across frameworks", () => {
    const docs = {
      ...import.meta.glob<string>("../../../problems/*/primer.md", {
        query: "?raw",
        import: "default",
        eager: true,
      }),
      ...import.meta.glob<string>(
        "../../../problems/{tensors,foundations,tokenization,transformer,sampling,kv-cache}/*/statement.md",
        {
          query: "?raw",
          import: "default",
          eager: true,
        },
      ),
    };
    const entries = Object.entries(docs);
    expect(entries.length).toBeGreaterThanOrEqual(60);

    for (const [file, md] of entries) {
      const frameworks: readonly (Framework | undefined)[] = md.includes("[!FRAMEWORK")
        ? ["torch", "jax", "mlx"]
        : [undefined];
      for (const fw of frameworks) {
        const html = render(md, fw);
        expect(html, `${file} (${fw ?? "all"}): katex-error`).not.toContain("katex-error");
        expect(html, `${file} (${fw ?? "all"}): raw directive`).not.toMatch(
          /\[!(FRAMEWORK|WORKED|CHECK|NOTE|TIP|WARNING)\b/,
        );
        // Catch broken Markdown tables caused by unescaped `|` inside `$...$` math.
        const tds = html.match(/<td[^>]*>[\s\S]*?<\/td>/g) ?? [];
        for (const td of tds) {
          const textOnly = td.replace(/<[^>]+>/g, "");
          expect(textOnly, `${file} (${fw ?? "all"}): raw $ inside table cell: ${textOnly}`).not.toContain(
            "$",
          );
        }
      }
    }
  }, 20_000);
});
