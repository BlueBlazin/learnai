import { ChevronLeft, ChevronRight } from "lucide-react";
import { IconButton } from "@/components/app/icon-button";
import { EmptyState, ErrorState, LoadingLines } from "@/components/app/states";
import type { AdoptControl } from "@/components/problem/adopt-piece";
import { EditorialPanel } from "@/components/problem/editorial-panel";
import { HintList } from "@/components/problem/hint-list";
import { ProblemHeader } from "@/components/problem/problem-header";
import { plainTitle } from "@/components/problem/problem-title";
import { SubmissionList } from "@/components/problem/submission-list";
import { SubmissionView } from "@/components/problem/submission-view";
import { ProblemFigures } from "@/components/prose/problem-figures";
import { Prose } from "@/components/prose/prose";
import { TrackFigures } from "@/components/prose/track-figures";
import { ReviewHidden } from "@/components/review/review-hidden";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { Framework, ProblemDetail, ProblemSummary } from "@/lib/api";
import {
  useReference,
  useSubmission,
  useSubmissions,
  useTrackPrimer,
  useUnlockEditorial,
} from "@/lib/api/queries";
import type { Place } from "@/lib/curriculum";
import type { StatementTab } from "@/lib/routes";
import { usePreferences } from "@/stores/preferences";
import { PaneToolbar } from "./pane-toolbar";

/** The scrolling page inside each tab: paper background, generous margins that tighten in a narrow pane. */
function PageScroll({ children }: { children: React.ReactNode }) {
  return (
    <ScrollArea className="h-full bg-paper">
      <div className="@container">
        <div className="px-6 pt-8 pb-24 @xl:px-gutter @xl:pt-10">{children}</div>
      </div>
    </ScrollArea>
  );
}

/**
 * The left half of the workspace: the statement and its companions (hints,
 * editorial, submissions) as tabs over one reading surface. During a review
 * (`reviewing`) the hints, the editorial and reference, and the code of earlier
 * submissions are replaced by a line saying they are hidden.
 */
export function StatementPane({
  problem,
  place,
  prerequisites,
  framework,
  hasPrimer = false,
  justSolved = false,
  tab,
  submissionId,
  onTabChange,
  onOpenSubmission,
  previous,
  next,
  onNavigate,
  reviewing = false,
  adopt,
  lessonTitle,
}: {
  /** The title of a chain lesson by problem id, for the rows of earlier lessons in a submission. */
  lessonTitle?: (id: string) => string | undefined;
  /** For a chain lesson: the action of its editorial that takes the reference's version of the lesson's part. */
  adopt?: AdoptControl;
  /** A review of this problem is in progress. */
  reviewing?: boolean;
  problem: ProblemDetail;
  /** Where the problem sits in the curriculum, for the header. */
  place?: Place | null;
  prerequisites: ProblemSummary[];
  framework: Framework | null;
  /** Whether the problem's module ships a primer (`primer.md`). */
  hasPrimer?: boolean;
  /** True right after an accepted submit in this session, to show a consolidation nudge. */
  justSolved?: boolean;
  tab: StatementTab;
  /** The submission open in the Submissions tab, if any. */
  submissionId: number | null;
  onTabChange: (tab: StatementTab) => void;
  onOpenSubmission: (id: number | null) => void;
  previous: ProblemSummary | null;
  next: ProblemSummary | null;
  onNavigate: (problem: ProblemSummary) => void;
}) {
  const activeTab: StatementTab = tab === "primer" && !hasPrimer ? "statement" : tab;
  const hintsRevealed = usePreferences((state) => state.hintsRevealed[problem.id] ?? 0);
  const revealHint = usePreferences((state) => state.revealHint);
  const submissions = useSubmissions(problem.id);
  const submission = useSubmission(submissionId);
  const unlock = useUnlockEditorial(problem.id);
  const primer = useTrackPrimer(problem.track, activeTab === "primer" && hasPrimer && !reviewing);
  const reference = useReference(
    problem.id,
    framework,
    problem.editorialUnlocked && activeTab === "editorial" && !reviewing,
  );

  // Figures in the statement, hints, and editorial all resolve against this problem's assets.
  return (
    <ProblemFigures problemId={problem.id}>
      <Tabs
        value={activeTab}
        onValueChange={(value) => onTabChange(value as StatementTab)}
        className="h-full"
      >
        <PaneToolbar className="@container items-stretch justify-between gap-2 pr-2 pl-4 @md:pl-6">
          <TabsList className="min-w-0 flex-1 gap-3.5 overflow-x-auto [scrollbar-width:none] @md:gap-5 [&::-webkit-scrollbar]:hidden">
            <TabsTrigger value="statement">Statement</TabsTrigger>
            {hasPrimer ? <TabsTrigger value="primer">Primer</TabsTrigger> : null}
            <TabsTrigger value="hints">Hints</TabsTrigger>
            <TabsTrigger value="editorial">Editorial</TabsTrigger>
            <TabsTrigger value="submissions">
              Submissions
              {submissions.data && submissions.data.length > 0 ? (
                <span className="tabular text-xs text-faint">{submissions.data.length}</span>
              ) : null}
            </TabsTrigger>
          </TabsList>
          <div className="flex shrink-0 items-center">
            <IconButton
              label={previous ? `Previous: ${plainTitle(previous.title)}` : "No previous problem"}
              disabled={!previous}
              onClick={() => previous && onNavigate(previous)}
            >
              <ChevronLeft />
            </IconButton>
            <IconButton
              label={next ? `Next: ${plainTitle(next.title)}` : "No next problem"}
              disabled={!next}
              onClick={() => next && onNavigate(next)}
            >
              <ChevronRight />
            </IconButton>
          </div>
        </PaneToolbar>

        <TabsContent value="statement">
          <PageScroll>
            <ProblemHeader problem={problem} place={place} prerequisites={prerequisites} />
            <Prose framework={framework} hideScaffolds={reviewing}>
              {problem.statement}
            </Prose>
          </PageScroll>
        </TabsContent>

        {hasPrimer ? (
          <TabsContent value="primer">
            <PageScroll>
              {reviewing ? (
                <ReviewHidden what="The module primer is" />
              ) : primer.error ? (
                <ErrorState
                  title="The module primer could not be loaded"
                  error={primer.error}
                  onRetry={() => void primer.refetch()}
                />
              ) : primer.isPending ? (
                <LoadingLines lines={8} className="max-w-measure" />
              ) : primer.data ? (
                <TrackFigures trackId={problem.track}>
                  <Prose framework={framework}>{primer.data}</Prose>
                </TrackFigures>
              ) : (
                <EmptyState title="No primer for this module">
                  This module does not ship a primer yet.
                </EmptyState>
              )}
            </PageScroll>
          </TabsContent>
        ) : null}

        <TabsContent value="hints">
          <PageScroll>
            {reviewing ? (
              <ReviewHidden what="The hints are" />
            ) : (
              <HintList
                hints={problem.hints}
                revealed={hintsRevealed}
                framework={framework}
                onReveal={(count) => revealHint(problem.id, count)}
              />
            )}
          </PageScroll>
        </TabsContent>

        <TabsContent value="editorial">
          <PageScroll>
            {reviewing ? (
              <ReviewHidden what="The editorial and the reference solution are" />
            ) : (
              <>
                {unlock.error ? (
                  <ErrorState title="The editorial could not be revealed" error={unlock.error} />
                ) : null}
                <EditorialPanel
                  unlocked={problem.editorialUnlocked}
                  editorial={problem.editorial}
                  reference={reference.data}
                  referenceError={reference.error}
                  framework={framework}
                  justSolved={justSolved}
                  revealing={unlock.isPending}
                  onReveal={() => unlock.mutate()}
                  chain={problem.chain}
                  adopt={adopt}
                />
              </>
            )}
          </PageScroll>
        </TabsContent>

        <TabsContent value="submissions">
          <PageScroll>
            {submissionId !== null ? (
              <SubmissionView
                submission={submission.data?.problemId === problem.id ? submission.data : undefined}
                error={
                  submission.error ??
                  (submission.data && submission.data.problemId !== problem.id
                    ? new Error("That submission belongs to a different problem.")
                    : null)
                }
                onBack={() => onOpenSubmission(null)}
                onRetry={() => void submission.refetch()}
                codeHidden={reviewing}
                chainLesson={problem.chain !== undefined}
                lessonTitle={lessonTitle}
              />
            ) : submissions.error ? (
              <ErrorState error={submissions.error} onRetry={() => void submissions.refetch()} />
            ) : !submissions.data ? (
              <LoadingLines />
            ) : submissions.data.length === 0 ? (
              <EmptyState title="No submissions yet">
                Submit runs your code against every case, hidden ones included, and keeps a copy of the code
                here.
              </EmptyState>
            ) : (
              <SubmissionList
                className="max-w-measure"
                submissions={submissions.data}
                onOpen={(item) => onOpenSubmission(item.id)}
              />
            )}
          </PageScroll>
        </TabsContent>
      </Tabs>
    </ProblemFigures>
  );
}
