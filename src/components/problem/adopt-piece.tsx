import { ConfirmDialog } from "@/components/app/confirm-dialog";
import { Notice } from "@/components/app/notice";
import { Section } from "@/components/app/page";
import { ErrorState } from "@/components/app/states";
import { Button } from "@/components/ui/button";
import type { AdoptResult, ChainPlace } from "@/lib/api";

/** What the editorial offers for a chain lesson: taking the reference's version of the lesson's part. */
export interface AdoptControl {
  /** Replaces the lesson's part of the file in the editor. */
  run: () => void;
  pending: boolean;
  /** What the last adoption did, until the lesson is left. */
  result: AdoptResult | null;
  error: Error | null;
}

function NameList({ names }: { names: string[] }) {
  return (
    <>
      {names.map((name, index) => (
        <span key={name}>
          {index > 0 ? ", " : null}
          <code className="font-mono">{name}</code>
        </span>
      ))}
    </>
  );
}

/**
 * The one action of a chain lesson's editorial: replace this lesson's part of
 * the learner's file with the reference's, so a learner who is stuck can go on
 * with a working library. The confirmation names what is replaced and says
 * that the rest of the file stays; afterward a line says what was done.
 */
export function AdoptPiece({ chain, adopt }: { chain: ChainPlace; adopt: AdoptControl }) {
  const names = [...chain.pieces, ...chain.extends];
  const done = adopt.result;
  return (
    <Section title="Use the reference for this lesson" className="max-w-measure pb-0">
      <div className="flex flex-col items-start gap-3">
        <p className="selectable text-sm text-pretty text-muted-foreground">
          If you are stuck, you can replace this lesson's part of your file with the reference's and go on
          with a working library. The lesson then counts as adopted, not solved.
        </p>
        {adopt.error ? (
          <ErrorState title="The file could not be changed" error={adopt.error} className="py-0" />
        ) : null}
        {done ? (
          <Notice tone="pass">
            {done.replaced.length > 0 ? (
              <>
                Replaced <NameList names={done.replaced} /> in your file.
              </>
            ) : null}
            {done.inserted.length > 0 ? (
              <>
                {done.replaced.length > 0 ? " " : null}Added <NameList names={done.inserted} />.
              </>
            ) : null}
            {done.replaced.length + done.inserted.length === 0
              ? "Your file already had the reference's version."
              : null}{" "}
            Submit to check the library and move on.
          </Notice>
        ) : null}
        <ConfirmDialog
          trigger={
            <Button variant="outline" size="sm" disabled={adopt.pending}>
              Replace my version
            </Button>
          }
          title="Replace this lesson's part of your file?"
          description={
            <>
              This replaces <NameList names={names} /> in your file with the reference's version, and adds
              what your file lacks. Everything else in your file stays as it is. The lesson will count as
              adopted, not solved, until you reset the file and solve it yourself.
            </>
          }
          confirmLabel="Replace my version"
          onConfirm={adopt.run}
        />
      </div>
    </Section>
  );
}
