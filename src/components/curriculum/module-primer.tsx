import { ArrowRight, BookOpen } from "lucide-react";
import { AppLink } from "@/components/app/app-link";
import { routes } from "@/lib/routes";

/**
 * Quiet hairline link row on a module's page leading to its standalone primer
 * reading screen (`/curriculum/$area/$module/primer`).
 */
export function ModulePrimer({ areaId, trackId }: { areaId: string; trackId: string }) {
  return (
    <div className="border-t border-rule py-2">
      <div className="group relative flex items-center justify-between gap-4 px-2 py-2 transition-colors hover:bg-accent/60">
        <span className="inline-flex min-w-0 items-center gap-2.5 text-sm font-semibold">
          <BookOpen
            className="size-4 shrink-0 text-muted-foreground transition-colors group-hover:text-foreground"
            aria-hidden
          />
          <AppLink to={routes.modulePrimer(areaId, trackId)} tone="quiet" stretched>
            Module primer
          </AppLink>
        </span>
        <span className="inline-flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground">
          Concepts and diagrams
          <ArrowRight className="size-3.5 transition-transform group-hover:translate-x-0.5" aria-hidden />
        </span>
      </div>
    </div>
  );
}
