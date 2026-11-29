import { cn } from "cn";
import {
  type ComponentProps,
  createContext,
  isValidElement,
  memo,
  type ReactNode,
  useContext,
  useState,
} from "react";
import Markdown, { type Components } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { DisclosureChevron } from "@/components/app/disclosure-chevron";
import { InlineButton } from "@/components/app/inline-button";
import { Notice } from "@/components/app/notice";
import { InteractiveFigure } from "@/components/figures/interactive-figure";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import type { Framework } from "@/lib/api";
import { FRAMEWORK_LABEL } from "@/lib/labels";
import { openExternal } from "@/lib/platform";
import { AssetFigureContext } from "./asset-figure-context";
import { CodeBlockContent } from "./code-block-content";
import { Figure } from "./figure";
import { ASSET_PREFIX, interactiveName, remarkProse } from "./remark-prose";

const CALLOUT_LABEL: Record<string, string> = { note: "Note", tip: "Tip", warning: "Warning" };

/** Active framework for filtering `[!FRAMEWORK ...]` prose blocks; absent shows every block. */
const FrameworkContext = createContext<Framework | null | undefined>(undefined);

/** When true (spaced-repetition review), `[!WORKED ...]` and `[!CHECK ...]` scaffolds are hidden. */
const HideScaffoldsContext = createContext(false);

const remarkPlugins = [remarkGfm, remarkMath, remarkProse];
const inlineRemarkPlugins = [remarkMath];
const rehypePlugins = [[rehypeKatex, { throwOnError: false, strict: false }]] as ComponentProps<
  typeof Markdown
>["rehypePlugins"];

function Pre({ children }: { children?: ReactNode }) {
  if (isValidElement<{ className?: string; children?: ReactNode }>(children)) {
    const language = /language-([\w-]+)/.exec(children.props.className ?? "")?.[1];
    return <CodeBlockContent code={String(children.props.children ?? "")} language={language} />;
  }
  return <pre>{children}</pre>;
}

/** One line of Markdown (math, emphasis, inline code) with no paragraph around it. */
const inlineComponents: Components = {
  p: ({ children }) => <>{children}</>,
  a: ({ children }) => <>{children}</>,
  img: () => null,
};

function InlineMarkdown({ children }: { children: string }) {
  return (
    <Markdown remarkPlugins={inlineRemarkPlugins} rehypePlugins={rehypePlugins} components={inlineComponents}>
      {children}
    </Markdown>
  );
}

function formatFrameworkList(list: string[]): string {
  return list.map((item) => FRAMEWORK_LABEL[item as Framework] ?? item).join(" / ");
}

function ProseFramework({ frameworks, children }: { frameworks: string; children?: ReactNode }) {
  const active = useContext(FrameworkContext);
  const list = frameworks
    .split(",")
    .map((item) => item.trim().toLowerCase())
    .filter(Boolean);
  if (active && !list.includes(active)) return null;
  const label = formatFrameworkList(list);
  return (
    <div className="prose-framework" data-frameworks={frameworks} data-filtered={active ? "true" : "false"}>
      {label ? <p className="prose-framework-label">{label}</p> : null}
      {children}
    </div>
  );
}

function ProseWorked({ title, children }: { title: string; children?: ReactNode }) {
  const hidden = useContext(HideScaffoldsContext);
  if (hidden) return null;
  return (
    <div className="prose-worked" data-title={title}>
      <Collapsible defaultOpen={false}>
        <CollapsibleTrigger className="prose-worked-trigger group/disclosure">
          <DisclosureChevron className="mt-1 group-hover/disclosure:text-foreground" />
          <span className="prose-worked-title">
            <InlineMarkdown>{title}</InlineMarkdown>
          </span>
        </CollapsibleTrigger>
        <CollapsibleContent className="prose-worked-body">{children}</CollapsibleContent>
      </Collapsible>
    </div>
  );
}

function ProseCheck({ question, children }: { question: string; children?: ReactNode }) {
  const hidden = useContext(HideScaffoldsContext);
  const [open, setOpen] = useState(false);
  if (hidden) return null;
  return (
    <div className="prose-check" data-question={question}>
      <p className="prose-check-label">Check your intuition</p>
      <p className="prose-check-question">
        <InlineMarkdown>{question}</InlineMarkdown>
      </p>
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger className="prose-check-trigger group/disclosure">
          <DisclosureChevron className="group-hover/disclosure:text-foreground" />
          <span>{open ? "Hide answer" : "Reveal answer"}</span>
        </CollapsibleTrigger>
        <CollapsibleContent className="prose-check-answer">{children}</CollapsibleContent>
      </Collapsible>
    </div>
  );
}

/**
 * A paragraph that holds only an image (see remark-prose.ts). A file under
 * `assets/` is drawn by whoever supplies the text's assets (`ProblemFigures`);
 * `interactive:<name>` is a figure built into the app; any other URL is an
 * ordinary image.
 */
function ProseFigure({
  src,
  number,
  alt,
  caption,
}: {
  src: string;
  number: number;
  alt: string;
  caption: string;
}) {
  const AssetFigure = useContext(AssetFigureContext);
  const captionNode = caption ? <InlineMarkdown>{caption}</InlineMarkdown> : null;
  const interactive = interactiveName(src);
  if (interactive !== null) {
    return <InteractiveFigure name={interactive} number={number} alt={alt} caption={captionNode} />;
  }
  if (!src.startsWith(ASSET_PREFIX)) {
    return (
      <Figure number={number} caption={captionNode}>
        <img src={src} alt={alt} />
      </Figure>
    );
  }
  if (!AssetFigure) {
    return (
      <Figure number={number} caption={captionNode}>
        <Notice>This figure belongs to a problem and cannot be shown here.</Notice>
      </Figure>
    );
  }
  return (
    <AssetFigure path={src.slice(ASSET_PREFIX.length)} number={number} alt={alt} caption={captionNode} />
  );
}

const components: Components = {
  pre: Pre,
  table: ({ node: _node, ...props }) => (
    <div className="table-scroll">
      <table {...props} />
    </div>
  ),
  a: ({ node: _node, href, children }) => (
    <InlineButton onClick={() => href && openExternal(href)}>{children}</InlineButton>
  ),
  aside: ({ node: _node, children, ...props }) => {
    const kind = (props as { "data-kind"?: string })["data-kind"] ?? "note";
    return (
      <aside {...props}>
        <p className="callout-label">{CALLOUT_LABEL[kind] ?? "Note"}</p>
        {children}
      </aside>
    );
  },
  div: ({ node: _node, children, ...props }) => {
    const data = props as Record<`data-${"frameworks" | "title" | "question"}`, string | undefined>;
    if (data["data-frameworks"] !== undefined) {
      return <ProseFramework frameworks={data["data-frameworks"]}>{children}</ProseFramework>;
    }
    if (data["data-title"] !== undefined) {
      return <ProseWorked title={data["data-title"]}>{children}</ProseWorked>;
    }
    if (data["data-question"] !== undefined) {
      return <ProseCheck question={data["data-question"]}>{children}</ProseCheck>;
    }
    return <div {...props}>{children}</div>;
  },
  figure: ({ node: _node, ...props }) => {
    const data = props as Record<`data-${"src" | "number" | "alt" | "caption"}`, string | number | undefined>;
    return (
      <ProseFigure
        src={String(data["data-src"] ?? "")}
        number={Number(data["data-number"] ?? 1)}
        alt={String(data["data-alt"] ?? "")}
        caption={String(data["data-caption"] ?? "")}
      />
    );
  },
};

export interface ProseProps {
  children: string;
  /** `reading` is the statement size; `compact` is for hints and panels. */
  size?: "reading" | "compact";
  /** Active framework for `[!FRAMEWORK ...]` blocks; omitted or null shows all. */
  framework?: Framework | null;
  /** Hides `[!WORKED ...]` and `[!CHECK ...]` learning scaffolds during review mode. */
  hideScaffolds?: boolean;
  className?: string;
}

/** The Markdown renderer behind `Prose`. Import `Prose` instead; this module is heavy. */
export const ProseContent = memo(function ProseContent({
  children,
  size = "reading",
  framework,
  hideScaffolds = false,
  className,
}: ProseProps) {
  return (
    <div className={cn("prose selectable", className)} data-size={size}>
      <FrameworkContext.Provider value={framework}>
        <HideScaffoldsContext.Provider value={hideScaffolds}>
          <Markdown remarkPlugins={remarkPlugins} rehypePlugins={rehypePlugins} components={components}>
            {children}
          </Markdown>
        </HideScaffoldsContext.Provider>
      </FrameworkContext.Provider>
    </div>
  );
});
