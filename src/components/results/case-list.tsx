import { cn } from "cn";
import type { ReactNode } from "react";
import { AppLink } from "@/components/app/app-link";
import { DisclosureChevron } from "@/components/app/disclosure-chevron";
import { RuledList } from "@/components/app/ruled-list";
import { ProblemTitle } from "@/components/problem/problem-title";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import type { CaseInfo, CaseResult } from "@/lib/api";
import { regressionRow, regressionTitle } from "@/lib/chain";
import { formatDuration } from "@/lib/format";
import { routes } from "@/lib/routes";
import { groupByStage, type ListedCase, stageComplete, stageCount } from "@/lib/stages";
import { CaseMark } from "./case-mark";
import { MetricList } from "./metric-list";
import { OutputBlock } from "./output-block";

type CaseDisplayState = "pending" | "running" | "done" | "not-run";

function hasDetail(result: CaseResult | null): result is CaseResult {
  return (
    result !== null &&
    (result.message !== null || result.detail !== null || result.stdout !== "" || result.metrics.length > 0)
  );
}

/** What a row shows in place of the case's own name and message; a regression row names its lesson. */
interface RowText {
  /** The row's name. */
  name: ReactNode;
  /** The name as plain text, for the tooltip. */
  title: string;
  /** The first line of the open row, above the message: which case of the lesson failed. */
  lead?: ReactNode;
  /** The message, when it is not the result's own. */
  message?: string | null;
  /** The last line of the open row: where to go. */
  footer?: ReactNode;
}

function Summary({
  info,
  state,
  result,
  expandable,
  text,
}: {
  info: CaseInfo;
  state: CaseDisplayState;
  result: CaseResult | null;
  expandable: boolean;
  text?: RowText;
}) {
  const mark = state === "done" && result ? result.status : state === "done" ? "not-run" : state;
  return (
    <span className="flex h-8 w-full items-center gap-2.5 px-3 text-left text-sm">
      <DisclosureChevron className={expandable ? undefined : "invisible"} />
      <CaseMark status={mark} />
      <span
        title={text?.title ?? info.name}
        className={cn(
          "min-w-0 truncate",
          state === "pending" || state === "not-run" ? "text-muted-foreground" : "text-foreground",
        )}
      >
        {text?.name ?? info.name}
      </span>
      <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground group-data-panel-open/disclosure:invisible">
        {result?.message ?? (state === "not-run" ? "Not run" : null)}
      </span>
      {result ? (
        <span className="tabular shrink-0 text-xs text-muted-foreground">
          {result.status === "skipped" ? "Skipped" : formatDuration(result.durationMs)}
        </span>
      ) : null}
    </span>
  );
}

/**
 * One test case in a run or a stored submission. Shows state, name, the one-line
 * failure reason, and time; opens to the full message, detail, captured output,
 * and metrics when there is anything to show. A skipped case (missing hardware,
 * a model that is not downloaded) says "Skipped" where the time would be and
 * gives its reason in body ink: it did not fail.
 */
function CaseRow({
  info,
  state,
  result,
  defaultOpen = false,
  text,
}: {
  info: CaseInfo;
  state: CaseDisplayState;
  result: CaseResult | null;
  defaultOpen?: boolean;
  text?: RowText;
}) {
  const failed = result?.status === "fail" || result?.status === "error" || result?.status === "timeout";
  if (!hasDetail(result)) {
    return (
      <li>
        <Summary info={info} state={state} result={result} expandable={false} text={text} />
      </li>
    );
  }
  const message = text?.message === undefined ? result.message : text.message;
  return (
    <li>
      <Collapsible defaultOpen={defaultOpen}>
        <CollapsibleTrigger className="group/disclosure block w-full rounded-sm outline-none hover:bg-accent/60 focus-visible:bg-accent">
          <Summary info={info} state={state} result={result} expandable text={text} />
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div className="flex flex-col gap-3 pt-1 pr-3 pb-4 pl-12">
            {text?.lead}
            {message ? (
              <p className={cn("selectable text-sm", failed ? "text-fail" : "text-foreground")}>{message}</p>
            ) : null}
            <MetricList metrics={result.metrics} />
            {result.detail ? <OutputBlock label="Detail">{result.detail}</OutputBlock> : null}
            {result.stdout ? <OutputBlock label="Printed output">{result.stdout}</OutputBlock> : null}
            {text?.footer}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </li>
  );
}

/**
 * The rows of a chain lesson's submit that stand for the earlier lessons: the
 * same file, judged by each earlier lesson's own cases. One row per lesson,
 * under its title. A row that did not pass opens to the case it stopped at,
 * that case's message and detail, and a link to the lesson.
 */
function EarlierLessons({
  cases,
  ended,
  firstFailure,
  lessonTitle,
}: {
  cases: ListedCase[];
  ended: boolean;
  firstFailure: string | undefined;
  lessonTitle?: (id: string) => string | undefined;
}) {
  const passed = cases.filter((c) => c.result?.status === "pass").length;
  return (
    <section aria-label="Earlier lessons">
      <GroupHeading
        heading="Earlier lessons"
        count={`${passed}/${cases.length} passed`}
        complete={passed === cases.length}
      />
      <RuledList ordered aria-label="Earlier lessons">
        {cases.map((c) => {
          const lesson = c.info.regression ?? "";
          const row = regressionRow(lesson, c.result);
          const title = regressionTitle(c.info.name, lessonTitle?.(lesson));
          const failed = c.result !== null && c.result.status !== "pass" && c.result.status !== "skipped";
          return (
            <CaseRow
              key={c.info.id}
              info={c.info}
              state={ended && c.state !== "done" ? "not-run" : c.state}
              result={c.result}
              defaultOpen={c.info.id === firstFailure}
              text={{
                name: <ProblemTitle text={title} />,
                title,
                message: row.message,
                lead: row.failedCase ? (
                  <p className="selectable text-sm text-foreground">
                    <span className="text-muted-foreground">Case: </span>
                    {row.failedCase}
                  </p>
                ) : undefined,
                footer: failed ? (
                  <AppLink to={routes.problem(lesson)} className="self-start text-sm">
                    Open this lesson
                  </AppLink>
                ) : undefined,
              }}
            />
          );
        })}
      </RuledList>
    </section>
  );
}

function GroupHeading({ heading, count, complete }: { heading: string; count: string; complete: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-4 px-3 pb-1.5">
      <h3 className="selectable min-w-0 truncate text-xs font-semibold" title={heading}>
        {heading}
      </h3>
      <span className={cn("tabular shrink-0 text-xs", complete ? "text-pass" : "text-muted-foreground")}>
        {count}
      </span>
    </div>
  );
}

function CaseRows({
  cases,
  ended,
  firstFailure,
  label,
}: {
  cases: ListedCase[];
  ended: boolean;
  /** Id of the case that starts open. */
  firstFailure: string | undefined;
  label?: string;
}) {
  return (
    <RuledList ordered aria-label={label}>
      {cases.map((c) => (
        <CaseRow
          key={c.info.id}
          info={c.info}
          state={ended && c.state !== "done" ? "not-run" : c.state}
          result={c.result}
          defaultOpen={c.info.id === firstFailure}
        />
      ))}
    </RuledList>
  );
}

/**
 * The list of cases for a live run or a stored submission. The first failure
 * starts open. When the problem has stages (a capstone), the cases are set
 * under one heading per stage, in the order the stages first appear, each with
 * its count of passed cases; the count follows the run as it streams. A submit
 * of a chain lesson also carries one row per earlier lesson of the chain; those
 * come last, as their own group, "Earlier lessons".
 */
export function CaseList({
  cases,
  ended,
  lessonTitle,
}: {
  cases: ListedCase[];
  /** True once the run is over: cases that never ran are labeled as such. */
  ended: boolean;
  /**
   * The title of a lesson by problem id, for the rows of earlier lessons.
   * Without it a row goes by the name the judge gave it.
   */
  lessonTitle?: (id: string) => string | undefined;
}) {
  const firstFailure = cases.find(
    (c) => c.result && c.result.status !== "pass" && c.result.status !== "skipped",
  )?.info.id;
  const own = cases.filter((c) => !c.info.regression);
  const earlier = cases.filter((c) => c.info.regression);
  const stages = groupByStage(own);
  const ownCases = !stages ? (
    <CaseRows cases={own} ended={ended} firstFailure={firstFailure} />
  ) : (
    stages.map((stage) => (
      <section key={stage.label} aria-label={stage.heading}>
        <GroupHeading heading={stage.heading} count={stageCount(stage)} complete={stageComplete(stage)} />
        <CaseRows cases={stage.cases} ended={ended} firstFailure={firstFailure} label={stage.heading} />
      </section>
    ))
  );
  if (!stages && earlier.length === 0) return ownCases;
  return (
    <div className="flex flex-col gap-5">
      {ownCases}
      {earlier.length > 0 ? (
        <EarlierLessons cases={earlier} ended={ended} firstFailure={firstFailure} lessonTitle={lessonTitle} />
      ) : null}
    </div>
  );
}
