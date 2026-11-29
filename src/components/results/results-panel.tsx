import { cn } from "cn";
import type { ReactNode } from "react";
import { SHORTCUTS, ShortcutHint } from "@/components/app/shortcut-hint";
import { EmptyState, ErrorState } from "@/components/app/states";
import { ScrollArea } from "@/components/ui/scroll-area";
import { isActive, logText, type RunState } from "@/lib/api/run-state";
import { isNotJudged } from "@/lib/labels";
import { CaseList } from "./case-list";
import { MetricList } from "./metric-list";
import { OutputBlock } from "./output-block";
import { RunProgress } from "./run-progress";
import { VerdictHeader } from "./verdict-header";

/**
 * Everything a run reports, live: preparing, streaming case results, the
 * verdict with metrics and limits, failure detail, captured output, and the
 * canceled and judge-failure states. A run that could not judge every case
 * (a model is not downloaded, the hardware is missing) is set apart from a
 * failure: its explanation is in body ink and `resolution` offers what fixes it.
 */
export function ResultsPanel({
  run,
  onCancel,
  actions,
  resolution,
  note,
  lessonTitle,
  idleHint = "Run checks your code against the public cases. Submit runs every case and records the attempt.",
}: {
  /** The title of a chain lesson by problem id, for the rows of earlier lessons. */
  lessonTitle?: (id: string) => string | undefined;
  /** What the empty panel says Run and Submit do; a review words it for the review. */
  idleHint?: string;
  run: RunState;
  onCancel: () => void;
  /** A line under the verdict that says what the run led to: where a review stands after it. */
  note?: ReactNode;
  /** Controls shown beside the verdict, for example a link to the stored submission. */
  actions?: ReactNode;
  /** Shown under the explanation of a not-judged run: the action that resolves it (a model download). */
  resolution?: ReactNode;
}) {
  if (run.phase === "idle") {
    return (
      <div className="h-full bg-paper px-4">
        <EmptyState title="No results yet">
          <p>{idleHint}</p>
          <p className="mt-3 flex gap-5">
            <ShortcutHint label="Run" keys={SHORTCUTS.run} />
            <ShortcutHint label="Submit" keys={SHORTCUTS.submit} />
          </p>
        </EmptyState>
      </div>
    );
  }

  const active = isActive(run);
  const notJudged = run.verdict !== null && isNotJudged(run.verdict);
  const finished = run.cases.filter((c) => c.state === "done").length;
  const diagnostics = logText(run.logs);
  // Diagnostics matter when the judge failed and `end` carried no detail of its own.
  const showDiagnostics =
    diagnostics !== "" &&
    run.detail === null &&
    (run.verdict === "harness_error" || run.verdict === "import_error");

  return (
    <ScrollArea className="h-full bg-paper">
      <div className="flex flex-col gap-4 px-4 pt-3.5 pb-8">
        {active ? (
          <RunProgress
            mode={run.mode}
            message={run.phase === "running" ? null : (run.preparingMessage ?? "Starting")}
            finished={finished}
            total={run.total}
            canceling={run.canceling}
            onCancel={onCancel}
          />
        ) : run.startError ? (
          <ErrorState title="The run could not start" error={run.startError} className="py-0" />
        ) : run.verdict ? (
          <VerdictHeader
            verdict={run.verdict}
            mode={run.mode}
            passed={run.passed}
            total={run.total}
            skipped={run.skipped}
            durationMs={run.durationMs}
            env={run.env}
            target={run.target}
            actions={actions}
          />
        ) : null}
        {!active && run.verdict ? note : null}

        {run.message ? (
          <p className={cn("selectable max-w-measure text-sm", notJudged ? "text-foreground" : "text-fail")}>
            {run.message}
          </p>
        ) : null}
        {notJudged ? resolution : null}
        {run.detail ? <OutputBlock label="Detail">{run.detail}</OutputBlock> : null}
        <MetricList metrics={run.metrics} />
        {showDiagnostics ? (
          <OutputBlock label="Judge output" tone={run.verdict === "import_error" ? "fail" : "neutral"}>
            {diagnostics}
          </OutputBlock>
        ) : null}
        {run.cases.length > 0 ? (
          <CaseList cases={run.cases} ended={!active} lessonTitle={lessonTitle} />
        ) : null}
      </div>
    </ScrollArea>
  );
}
