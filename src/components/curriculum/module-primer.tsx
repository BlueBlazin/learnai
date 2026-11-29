import { useState } from "react";
import { DisclosureChevron } from "@/components/app/disclosure-chevron";
import { ErrorState, LoadingLines } from "@/components/app/states";
import { Prose } from "@/components/prose/prose";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { useTrackPrimer } from "@/lib/api/queries";

/**
 * A module's one-page mental model and structural rules (`primer.md`), kept
 * behind a quiet hairline disclosure above the core problem list and fetched
 * only when opened.
 */
export function ModulePrimer({ trackId }: { trackId: string }) {
  const [open, setOpen] = useState(false);
  const primer = useTrackPrimer(trackId, open);

  return (
    <section className="border-t border-rule pt-3 pb-8">
      <Collapsible open={open} onOpenChange={setOpen}>
        <CollapsibleTrigger className="group/disclosure flex w-full cursor-pointer items-baseline justify-between gap-4 text-left outline-none">
          <span className="inline-flex items-center gap-2 text-sm font-semibold text-foreground transition-colors group-hover/disclosure:text-primary group-focus-visible/disclosure:text-primary">
            <DisclosureChevron className="group-hover/disclosure:text-foreground" />
            Mental model &amp; primer
          </span>
          <span className="text-xs text-muted-foreground">
            The core rules behind this module, on one page.
          </span>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <div className="pt-5 pb-2">
            {primer.error ? (
              <ErrorState
                title="The primer could not be loaded"
                error={primer.error}
                onRetry={() => void primer.refetch()}
                className="py-0"
              />
            ) : primer.isPending ? (
              <LoadingLines lines={6} className="max-w-measure" />
            ) : primer.data ? (
              <Prose>{primer.data}</Prose>
            ) : null}
          </div>
        </CollapsibleContent>
      </Collapsible>
    </section>
  );
}
