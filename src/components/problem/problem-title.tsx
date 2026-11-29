import { Fragment } from "react";

const CODE_SPAN = /`([^`]+)`/g;

/** Removes Markdown inline-code backticks for plain-text labels and tooltips. */
export function plainTitle(text: string): string {
  return text.replace(CODE_SPAN, "$1");
}

interface Segment {
  key: string;
  code: boolean;
  value: string;
}

function splitTitle(text: string): Segment[] {
  const segments: Segment[] = [];
  let cursor = 0;
  for (const match of text.matchAll(CODE_SPAN)) {
    const start = match.index ?? 0;
    if (start > cursor) {
      segments.push({ key: `t-${cursor}`, code: false, value: text.slice(cursor, start) });
    }
    segments.push({ key: `c-${start}`, code: true, value: match[1] ?? "" });
    cursor = start + match[0].length;
  }
  if (cursor < text.length) {
    segments.push({ key: `t-${cursor}`, code: false, value: text.slice(cursor) });
  }
  return segments;
}

/**
 * Renders a problem title with Markdown inline-code spans (such as
 * ``Masks and `where` ``) set in monospace instead of literal backticks.
 */
export function ProblemTitle({ text }: { text: string }) {
  if (!text.includes("`")) return text;
  // Single inline wrapper keeps text and code on one baseline inside flex links (`AppLink`).
  return (
    <span className="inline">
      {splitTitle(text).map((segment) =>
        segment.code ? (
          <code
            key={segment.key}
            className="align-baseline font-mono text-[0.94em] tracking-[-0.01em] [font-variant-ligatures:none]"
          >
            {segment.value}
          </code>
        ) : (
          <Fragment key={segment.key}>{segment.value}</Fragment>
        ),
      )}
    </span>
  );
}
