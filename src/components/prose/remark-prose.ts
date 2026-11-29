/**
 * The Markdown transforms prose needs beyond GFM and math, as one remark plugin.
 *
 * GitHub-style alerts become callouts:
 *
 *     > [!NOTE]
 *     > Text of the note.
 *
 * The blockquote becomes an `<aside class="callout" data-kind="note">`. Kinds:
 * note, tip, warning.
 *
 * Pedagogical directives also extend blockquotes:
 * - `> [!FRAMEWORK torch]` (or `jax,mlx`) -> `<div class="prose-framework" data-frameworks="...">`
 * - `> [!WORKED Optional title]` -> `<div class="prose-worked" data-title="...">`
 * - `> [!CHECK Question with inline code or math?]` -> `<div class="prose-check" data-question="...">`
 *
 * Anything else stays an ordinary quotation.
 *
 * A paragraph that holds nothing but an image becomes a numbered figure:
 *
 *     ![The caption, set beneath the figure.](assets/rotation.svg)
 *
 * The paragraph becomes a `<figure data-src data-number data-alt data-caption>`;
 * figures are numbered in document order from 1. `data-caption` is the caption
 * as the author wrote it (Markdown: it may hold math and emphasis), `data-alt`
 * the same as plain text. An image inside a sentence stays an inline image.
 *
 * A figure whose URL is `interactive:<name>` is one the app draws itself:
 *
 *     ![The caption.](interactive:sampler-order)
 *
 * It is numbered like any other and also carries `data-interactive="<name>"`.
 *
 * And punctuation that follows inline math is bound to it (`bindMathPunctuation`).
 */

/** Image URLs under this prefix name a file in the problem's `assets/` directory. */
export const ASSET_PREFIX = "assets/";

/** Image URLs under this prefix name an interactive figure built into the app. */
export const INTERACTIVE_PREFIX = "interactive:";

/** The name in `interactive:<name>`, or null for any other URL. The name may be one the app does not have. */
export function interactiveName(url: string): string | null {
  return url.startsWith(INTERACTIVE_PREFIX) ? url.slice(INTERACTIVE_PREFIX.length) : null;
}

interface Node {
  type: string;
  value?: string;
  url?: string;
  alt?: string | null;
  position?: { start: { offset?: number }; end: { offset?: number } };
  children?: Node[];
  data?: { hName?: string; hProperties?: Record<string, unknown> };
}

const MARKER = /^\[!(NOTE|TIP|WARNING)\][ \t]*\n?/i;
const DIRECTIVE_PREFIX = /^\[!(FRAMEWORK|WORKED|CHECK)(?:[\s\]]|$)/i;
const FRAMEWORK_LINE = /^\[!FRAMEWORK[ \t]+([a-z0-9_,-]+)\][ \t]*$/i;
const WORKED_LINE = /^\[!WORKED(?:[ \t]+(.+))?\][ \t]*$/i;
const CHECK_LINE = /^\[!CHECK[ \t]+(.+)\][ \t]*$/i;

/** Serializes inline AST nodes back to Markdown when source positions are absent (e.g. unit tests). */
function serializeInline(nodes: Node[]): string {
  return nodes
    .map((node) => {
      if (node.type === "text") return node.value ?? "";
      if (node.type === "inlineCode") {
        const val = node.value ?? "";
        return val.includes("`") ? `\`\` ${val} \`\`` : `\`${val}\``;
      }
      if (node.type === "inlineMath") return `$${node.value ?? ""}$`;
      if (node.type === "emphasis") return `*${serializeInline(node.children ?? [])}*`;
      if (node.type === "strong") return `**${serializeInline(node.children ?? [])}**`;
      if (node.children) return serializeInline(node.children);
      return node.value ?? "";
    })
    .join("");
}

/**
 * Splits a blockquote's opening paragraph into its raw Markdown first line
 * (preserving inline code, math, and emphasis) and the remaining inline nodes
 * after the first line break.
 */
function splitFirstLine(paragraph: Node, source: string): { rawLine: string; remainder: Node[] } | null {
  const children = paragraph.children ?? [];
  const firstChild = children[0];
  if (firstChild?.type !== "text" || !firstChild.value || !DIRECTIVE_PREFIX.test(firstChild.value)) {
    return null;
  }

  const lineNodes: Node[] = [];
  const remainder: Node[] = [];
  let splitDone = false;

  for (const child of children) {
    if (splitDone) {
      remainder.push(child);
      continue;
    }
    if (child.type === "break") {
      splitDone = true;
      continue;
    }
    if (child.type === "text" && child.value !== undefined) {
      const nl = child.value.indexOf("\n");
      if (nl !== -1) {
        const before = child.value.slice(0, nl);
        if (before !== "") lineNodes.push({ ...child, value: before });
        const after = child.value.slice(nl + 1);
        if (after !== "") remainder.push({ ...child, value: after });
        splitDone = true;
        continue;
      }
    }
    lineNodes.push(child);
  }

  let rawLine: string;
  const start = paragraph.position?.start.offset;
  const end = paragraph.position?.end.offset;
  if (source !== "" && start !== undefined && end !== undefined) {
    const slice = source.slice(start, end);
    const nl = slice.indexOf("\n");
    rawLine = (nl === -1 ? slice : slice.slice(0, nl)).replace(/\r$/, "");
  } else {
    rawLine = serializeInline(lineNodes);
  }

  return { rawLine, remainder };
}

function applyBlockquoteDirective(node: Node, source: string): void {
  const first = node.children?.[0];
  if (first?.type !== "paragraph" || !first.children) return;

  const text = first.children[0];
  const calloutMatch = text?.type === "text" && text.value ? MARKER.exec(text.value) : null;
  if (calloutMatch && text?.value !== undefined) {
    const kind = (calloutMatch[1] ?? "note").toLowerCase();
    text.value = text.value.slice(calloutMatch[0].length);
    if (text.value === "") first.children.shift();
    if (first.children.length === 0) node.children?.shift();
    node.data = {
      ...node.data,
      hName: "aside",
      hProperties: { className: ["callout"], "data-kind": kind },
    };
    return;
  }

  const split = splitFirstLine(first, source);
  if (!split) return;
  const { rawLine, remainder } = split;

  const frameworkMatch = FRAMEWORK_LINE.exec(rawLine);
  if (frameworkMatch?.[1]) {
    const frameworks = frameworkMatch[1]
      .toLowerCase()
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .join(",");
    if (frameworks === "") return;
    if (remainder.length > 0) first.children = remainder;
    else node.children?.shift();
    node.data = {
      ...node.data,
      hName: "div",
      hProperties: { className: ["prose-framework"], "data-frameworks": frameworks },
    };
    return;
  }

  const workedMatch = WORKED_LINE.exec(rawLine);
  if (workedMatch) {
    const title = workedMatch[1]?.trim() || "Worked example";
    if (remainder.length > 0) first.children = remainder;
    else node.children?.shift();
    node.data = {
      ...node.data,
      hName: "div",
      hProperties: { className: ["prose-worked"], "data-title": title },
    };
    return;
  }

  const checkMatch = CHECK_LINE.exec(rawLine);
  if (checkMatch?.[1]) {
    const question = checkMatch[1].trim();
    if (question === "") return;
    if (remainder.length > 0) first.children = remainder;
    else node.children?.shift();
    node.data = {
      ...node.data,
      hName: "div",
      hProperties: { className: ["prose-check"], "data-question": question },
    };
  }
}

/** The image of a paragraph that contains only that image (and whitespace), if it is one. */
function soleImage(node: Node): Node | null {
  if (node.type !== "paragraph") return null;
  const content = (node.children ?? []).filter((child) => !(child.type === "text" && !child.value?.trim()));
  const only = content.length === 1 ? content[0] : undefined;
  return only?.type === "image" ? only : null;
}

/**
 * The caption of an image as written between `![` and `](`. The syntax tree
 * keeps only the plain-text `alt`, which loses math and emphasis, so the label
 * is cut from the source; without positions the plain text stands in.
 */
function captionSource(image: Node, source: string): string {
  const start = image.position?.start.offset;
  const end = image.position?.end.offset;
  const raw = start !== undefined && end !== undefined ? source.slice(start, end) : "";
  const close = raw.lastIndexOf("](");
  return raw.startsWith("![") && close !== -1 ? raw.slice(2, close) : (image.alt ?? "");
}

interface State {
  source: string;
  figures: number;
}

function visit(node: Node, counter: State): void {
  const image = soleImage(node);
  if (image) {
    counter.figures += 1;
    const interactive = interactiveName(image.url ?? "");
    node.children = [];
    node.data = {
      ...node.data,
      hName: "figure",
      hProperties: {
        "data-src": image.url ?? "",
        "data-number": counter.figures,
        "data-alt": image.alt ?? "",
        "data-caption": captionSource(image, counter.source),
        ...(interactive === null ? {} : { "data-interactive": interactive }),
      },
    };
    return;
  }
  if (node.type === "blockquote") {
    applyBlockquoteDirective(node, counter.source);
  }
  if (node.children && node.type !== "mathWithPunctuation") {
    node.children = bindMathPunctuation(node.children);
  }
  for (const child of node.children ?? []) visit(child, counter);
}

const LEADING_PUNCTUATION = /^[,.;:!?)\]]+/;

/**
 * Keeps punctuation that follows inline math on the same line as the math.
 * Without this the browser may wrap between a formula and its comma.
 */
function bindMathPunctuation(children: Node[]): Node[] {
  const out: Node[] = [];
  for (let i = 0; i < children.length; i++) {
    const node = children[i] as Node;
    const next = children[i + 1];
    const match =
      node.type === "inlineMath" && next?.type === "text" && next.value
        ? LEADING_PUNCTUATION.exec(next.value)
        : null;
    if (match && next?.value !== undefined) {
      next.value = next.value.slice(match[0].length);
      out.push({
        type: "mathWithPunctuation",
        data: { hName: "span", hProperties: { className: ["math-nowrap"] } },
        children: [node, { type: "text", value: match[0] }],
      });
    } else {
      out.push(node);
    }
  }
  return out;
}

export function remarkProse() {
  return (tree: unknown, file?: unknown) =>
    visit(tree as Node, { source: file === undefined ? "" : String(file), figures: 0 });
}
