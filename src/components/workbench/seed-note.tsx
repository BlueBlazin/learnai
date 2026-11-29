import { AppLink } from "@/components/app/app-link";
import { Notice } from "@/components/app/notice";
import { plainTitle } from "@/components/problem/problem-title";
import { lessonName, type SeedSummary } from "@/lib/chain";
import { routes } from "@/lib/routes";

/**
 * One line under the editor toolbar of a chain lesson: what the file in the
 * editor was started from. Either the learner's own accepted file of the
 * previous lesson, or, when that lesson is not solved, the course's version of
 * the library up to there. The previous lesson is a link. When the learner's
 * file could not be carried over, the line says so and gives the reason.
 */
export function SeedNote({
  summary,
  previousTitle,
  notes = [],
}: {
  summary: SeedSummary;
  /** The previous lesson's title, for the link's tooltip. */
  previousTitle?: string;
  /** What the merge wants the learner to know, in its own words. */
  notes?: string[];
}) {
  if (summary.kind === "blanked") {
    return <Line>This review starts from your accepted file, with this lesson's part blanked.</Line>;
  }
  const name = lessonName(summary.number);
  const lesson =
    summary.previous === null ? (
      name
    ) : (
      <AppLink to={routes.problem(summary.previous)} className="text-xs">
        <span title={previousTitle ? plainTitle(previousTitle) : undefined}>{name}</span>
      </AppLink>
    );
  if (summary.kind === "failed") {
    return (
      <Notice tone="warn" layout="strip">
        Your solution to {lesson} could not be carried over, so this file starts from the course's version of
        the library. {sentence(summary.reason)}
      </Notice>
    );
  }
  return (
    <Line>
      {summary.kind === "own" ? (
        <>Started from your solution to {lesson}.</>
      ) : (
        <>
          {lesson} is not solved yet, so this file starts from the course's version of the library up to
          there.
        </>
      )}
      {notes.map((note) => (
        <span key={note}> {sentence(note)}</span>
      ))}
    </Line>
  );
}

function Line({ children }: { children: React.ReactNode }) {
  return (
    <p className="selectable shrink-0 border-b bg-background px-3 py-1.5 text-xs text-muted-foreground">
      {children}
    </p>
  );
}

/** A message from the judge as a sentence: capitalized, with a full stop. */
function sentence(text: string): string {
  const trimmed = text.trim();
  if (trimmed === "") return "";
  const capitalized = trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
  return /[.!?]$/.test(capitalized) ? capitalized : `${capitalized}.`;
}
