import { Play, RotateCcw } from "lucide-react";
import { type KeyboardEvent, useCallback, useEffect, useRef, useState } from "react";
import { OutputBlock } from "@/components/results/output-block";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { backend, type Framework, type ScratchResult } from "@/lib/api";
import { formatDuration } from "@/lib/format";
import { FRAMEWORK_LABEL } from "@/lib/labels";
import { IS_MAC, isModKey } from "@/lib/platform";

const STARTER: Record<Framework, string> = {
  torch: "# Try expressions or call your functions directly\nx = torch.arange(6).reshape(2, 3)\nx[:, None]\n",
  jax: "# Try expressions or call your functions directly\nx = jnp.arange(6).reshape(2, 3)\nx[:, None]\n",
  mlx: "# Try expressions or call your functions directly\nx = mx.arange(6).reshape(2, 3)\nx[:, None]\n",
  python: "# Try expressions or call your functions directly\n",
};

/**
 * Lightweight tensor scratchpad for probing shapes, dtypes, and expressions
 * against the active framework with the editor's current functions preloaded.
 */
export function ScratchpadPanel({
  framework,
  solutionCode,
  problemId,
}: {
  framework: Framework;
  solutionCode?: string;
  /** The problem the snippet belongs to: its libraries can be imported in the snippet. */
  problemId?: string;
}) {
  const [code, setCode] = useState(() => STARTER[framework]);
  const [touched, setTouched] = useState(false);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<ScratchResult | null>(null);
  const [requestError, setRequestError] = useState<string | null>(null);
  const runSeq = useRef(0);

  // Swap the default starter when the learner switches frameworks before editing.
  useEffect(() => {
    if (!touched) {
      setCode(STARTER[framework]);
    }
    setResult(null);
    setRequestError(null);
  }, [framework, touched]);

  const execute = useCallback(async () => {
    if (running) return;
    const seq = ++runSeq.current;
    setRunning(true);
    setRequestError(null);
    try {
      const next = await backend.runScratch(framework, code, solutionCode, problemId);
      if (runSeq.current === seq) setResult(next);
    } catch (error) {
      if (runSeq.current === seq) {
        setResult(null);
        setRequestError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (runSeq.current === seq) setRunning(false);
    }
  }, [code, framework, problemId, running, solutionCode]);

  const onReset = () => {
    setCode(STARTER[framework]);
    setTouched(false);
    setResult(null);
    setRequestError(null);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && isModKey(event.nativeEvent) && !event.shiftKey && !event.altKey) {
      event.preventDefault();
      void execute();
      return;
    }
    if (event.key === "Tab" && !event.shiftKey && !event.metaKey && !event.ctrlKey && !event.altKey) {
      event.preventDefault();
      const target = event.currentTarget;
      const start = target.selectionStart;
      const end = target.selectionEnd;
      const next = `${code.slice(0, start)}    ${code.slice(end)}`;
      setCode(next);
      setTouched(true);
      requestAnimationFrame(() => {
        target.selectionStart = start + 4;
        target.selectionEnd = start + 4;
      });
    }
  };

  const shortcut = IS_MAC ? "⌘↵" : "Ctrl+Enter";
  const hasOutput =
    result !== null && (result.value !== null || result.stdout !== "" || result.error !== null);

  return (
    <ScrollArea className="h-full bg-paper">
      <div className="@container flex flex-col gap-3 px-4 pt-3 pb-6" data-scratchpad="">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="min-w-0 text-xs text-muted-foreground">
            <span className="font-medium text-foreground">{FRAMEWORK_LABEL[framework]}</span>
            <span aria-hidden className="mx-1.5 text-faint">
              ·
            </span>
            Your editor functions are loaded automatically. Press{" "}
            <kbd className="font-mono text-foreground">{shortcut}</kbd> to run.
          </p>
          <div className="flex shrink-0 items-center gap-1.5">
            {result ? (
              <span className="tabular mr-1 text-xs text-muted-foreground">
                {formatDuration(result.durationMs)}
              </span>
            ) : null}
            <Button variant="ghost" size="xs" onClick={onReset} disabled={running}>
              <RotateCcw aria-hidden />
              Reset
            </Button>
            <Button variant="outline" size="xs" onClick={() => void execute()} disabled={running}>
              <Play aria-hidden />
              {running ? "Running…" : "Run"}
            </Button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 @2xl:grid-cols-2">
          <textarea
            aria-label="Tensor scratchpad code"
            value={code}
            onChange={(event) => {
              setCode(event.target.value);
              setTouched(true);
            }}
            onKeyDown={onKeyDown}
            rows={5}
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
            className="selectable min-h-28 w-full resize-y rounded-md border border-border bg-listing px-3 py-2 font-mono text-code text-foreground outline-none focus-visible:border-ring focus-visible:ring-2 focus-visible:ring-ring/40"
          />

          <div className="flex min-w-0 flex-col gap-2.5">
            {requestError ? (
              <OutputBlock label="Error" tone="fail">
                {requestError}
              </OutputBlock>
            ) : result ? (
              <>
                {result.value !== null ? <OutputBlock label="Value">{result.value}</OutputBlock> : null}
                {result.stdout !== "" ? (
                  <OutputBlock label="Printed output">{result.stdout}</OutputBlock>
                ) : null}
                {result.error !== null ? (
                  <OutputBlock label="Error" tone="fail">
                    {result.error}
                  </OutputBlock>
                ) : null}
                {!hasOutput ? <p className="text-xs text-muted-foreground">Ran with no output.</p> : null}
              </>
            ) : (
              <p className="pt-1 text-xs text-muted-foreground">
                Run an expression to inspect its value, shape, and dtype.
              </p>
            )}
          </div>
        </div>
      </div>
    </ScrollArea>
  );
}
