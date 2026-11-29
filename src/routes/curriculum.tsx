import { createLazyRoute, getRouteApi } from "@tanstack/react-router";
import { ArrowLeft, ArrowRight } from "lucide-react";
import { useMemo } from "react";
import { AppLink } from "@/components/app/app-link";
import { Page, PageHeader, Section } from "@/components/app/page";
import { EmptyState, ErrorState, LoadingLines } from "@/components/app/states";
import { AreaEntry, areaCounts } from "@/components/curriculum/area-entry";
import { AreaSummary } from "@/components/curriculum/area-summary";
import { ModuleHeader } from "@/components/curriculum/module-header";
import { ModuleNeighbors } from "@/components/curriculum/module-neighbors";
import { ModulePlates } from "@/components/curriculum/module-plates";
import { ModulePrimer } from "@/components/curriculum/module-primer";
import { ModuleRowList } from "@/components/curriculum/module-row-list";
import { ModuleSwatch } from "@/components/curriculum/module-swatch";
import { ProblemRowList } from "@/components/problem/problem-row-list";
import { ProblemTitle } from "@/components/problem/problem-title";
import { Prose } from "@/components/prose/prose";
import { TrackFigures } from "@/components/prose/track-figures";
import { useCurriculum } from "@/hooks/use-curriculum";
import { useGo } from "@/hooks/use-go";
import { isDone } from "@/lib/api";
import { useProblems, useTrackPrimer } from "@/lib/api/queries";
import {
  areaOrder,
  type Curriculum,
  type CurriculumArea,
  type CurriculumModule,
  findArea,
  findModule,
  moduleEntries,
  nextCore,
  nextInArea,
  siblings,
} from "@/lib/curriculum";
import { moduleColorVars } from "@/lib/module-colors";
import { unmetOutOfOrder, unmetPrerequisites } from "@/lib/prerequisites";
import { routes } from "@/lib/routes";

const areaApi = getRouteApi("/curriculum/$area");
const moduleApi = getRouteApi("/curriculum/$area/$module");
const primerApi = getRouteApi("/curriculum/$area/$module/primer");

/** The states every Curriculum screen shares: failed, loading, and an empty catalog. */
function CurriculumGate({ children }: { children: (curriculum: Curriculum) => React.ReactNode }) {
  const { curriculum, error, retry } = useCurriculum();
  if (error) {
    return (
      <Page>
        <ErrorState title="The curriculum could not be loaded" error={error} onRetry={retry} />
      </Page>
    );
  }
  if (!curriculum) {
    return (
      <Page>
        <LoadingLines lines={10} className="max-w-measure" />
      </Page>
    );
  }
  if (curriculum.areas.length === 0) {
    return (
      <Page>
        <EmptyState title="There are no modules yet">
          A module is a track under problems/ in the content root. The curriculum fills in once the catalog
          has one.
        </EmptyState>
      </Page>
    );
  }
  return children(curriculum);
}

function NotFound({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Page>
      <EmptyState title={title} action={<AppLink to={routes.curriculum()}>Open the Curriculum</AppLink>}>
        {children}
      </EmptyState>
    </Page>
  );
}

/** An area's screen: its title, where the learner stands, and its modules as plates. */
function AreaView({ area, loose }: { area: CurriculumArea; loose: CurriculumModule[] }) {
  const go = useGo();
  const next = nextCore(area);
  return (
    <Page key={area.id}>
      <div style={moduleColorVars(area.modules)}>
        <PageHeader title={area.title} description={area.description || undefined} />
        <div className="pb-10">
          <AreaSummary area={area} next={next} />
        </div>
        <Section title="Modules" aside={areaCounts(area)}>
          <ModulePlates
            modules={area.modules}
            currentId={next?.module.track.id}
            onOpen={(module) => go(routes.module(area.id, module.track.id))}
          />
        </Section>
      </div>
      {loose.length > 0 ? (
        <Section title="More modules" aside="Outside every area.">
          <ModuleRowList modules={loose} label="Modules outside every area" />
        </Section>
      ) : null}
    </Page>
  );
}

function CurriculumScreen() {
  return (
    <CurriculumGate>
      {(curriculum) => {
        const [only] = curriculum.areas;
        // With one area there is nothing to choose: the Curriculum is that area.
        if (only && curriculum.areas.length === 1) return <AreaView area={only} loose={curriculum.loose} />;
        return (
          <Page>
            <h1 className="sr-only">Curriculum</h1>
            {curriculum.areas.map((area) => (
              <AreaEntry key={area.id} area={area} />
            ))}
          </Page>
        );
      }}
    </CurriculumGate>
  );
}

function AreaScreen() {
  const { area: areaId } = areaApi.useParams();
  return (
    <CurriculumGate>
      {(curriculum) => {
        const area = findArea(curriculum, areaId);
        if (!area) {
          return (
            <NotFound title="There is no such area">Nothing in the curriculum is called "{areaId}".</NotFound>
          );
        }
        return <AreaView area={area} loose={area === curriculum.areas[0] ? curriculum.loose : []} />;
      }}
    </CurriculumGate>
  );
}

/** A module's page: its header, its core and further problems, and the modules beside it. */
function ModuleView({
  curriculum,
  area,
  module,
}: {
  curriculum: Curriculum;
  area: CurriculumArea;
  module: CurriculumModule;
}) {
  const problems = useProblems();
  const around = siblings(curriculum, module);
  const order = useMemo(
    () => (module.loose ? moduleEntries(module).map((entry) => entry.problem) : areaOrder(area)),
    [module, area],
  );
  // Computed over the whole catalog, then cut down to what the page's own order does not already say.
  const unmet = useMemo(
    () => unmetOutOfOrder(unmetPrerequisites(problems.data ?? []), order),
    [problems.data, order],
  );
  const nextId = module.loose ? null : nextInArea(area)?.problem.id;
  const named = module.loose ? module.track.title : `Module ${module.numeral}`;
  return (
    <Page key={module.track.id}>
      <div style={moduleColorVars(around)}>
        <ModuleHeader module={module} areaTitle={area.title} />
        {module.track.hasPrimer ? <ModulePrimer areaId={module.areaId} trackId={module.track.id} /> : null}
        {module.core.length > 0 ? (
          <Section title="Core" aside="Recommended problems in order">
            <ProblemRowList
              entries={module.core}
              nextId={nextId}
              unmet={unmet}
              label={`${named} core problems`}
            />
          </Section>
        ) : null}
        {module.further.length > 0 ? (
          <Section
            title="Further"
            aside={
              module.core.length > 0 ? "Optional extra practice" : "All problems in this module are optional"
            }
          >
            <ProblemRowList
              entries={module.further}
              nextId={nextId}
              unmet={unmet}
              label={`${named} further problems`}
            />
          </Section>
        ) : null}
        {module.total === 0 ? (
          <EmptyState title="This module has no problems yet" className="pb-10">
            Its problems appear here once the catalog has them.
          </EmptyState>
        ) : null}
        <ModuleNeighbors previous={around[module.number - 2]} next={around[module.number]} />
      </div>
    </Page>
  );
}

function ModuleScreen() {
  const { area: areaId, module: moduleId } = moduleApi.useParams();
  return (
    <CurriculumGate>
      {(curriculum) => {
        const area = findArea(curriculum, areaId);
        if (!area) {
          return (
            <NotFound title="There is no such area">Nothing in the curriculum is called "{areaId}".</NotFound>
          );
        }
        const module = findModule(curriculum, areaId, moduleId);
        if (!module) {
          return (
            <NotFound title="There is no such module">
              {area.title} has no module called "{moduleId}".
            </NotFound>
          );
        }
        return <ModuleView curriculum={curriculum} area={area} module={module} />;
      }}
    </CurriculumGate>
  );
}

/** A module's standalone primer reading page: header, typeset prose with track figures, and footer nav. */
function PrimerView({
  curriculum,
  area,
  module,
}: {
  curriculum: Curriculum;
  area: CurriculumArea;
  module: CurriculumModule;
}) {
  const around = siblings(curriculum, module);
  const primer = useTrackPrimer(module.track.id, module.track.hasPrimer);
  const nextProblem =
    moduleEntries(module).find((entry) => !isDone(entry.problem.status))?.problem ??
    module.core[0]?.problem ??
    module.further[0]?.problem ??
    null;

  return (
    <Page key={module.track.id}>
      <div style={moduleColorVars(around)}>
        <header className="max-w-measure pb-8">
          <AppLink
            to={routes.module(area.id, module.track.id)}
            tone="quiet"
            className="mb-5 text-xs text-muted-foreground"
          >
            <ArrowLeft data-icon="inline-start" />
            Back to {module.track.title}
          </AppLink>
          <p className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
            <span className="inline-flex items-center gap-2">
              <ModuleSwatch color={module.color} />
              {module.loose ? "Module" : `Module ${module.numeral}`}
            </span>
            <AppLink to={routes.area(module.areaId)} tone="quiet" className="text-muted-foreground">
              {area.title}
            </AppLink>
          </p>
          <h1 className="selectable mt-2 font-serif text-3xl font-medium tracking-tight text-balance">
            {module.track.title} primer
          </h1>
        </header>

        <div className="border-t border-rule pt-8">
          {!module.track.hasPrimer ? (
            <EmptyState title="No primer for this module">This module does not ship a primer yet.</EmptyState>
          ) : primer.error ? (
            <ErrorState
              title="The module primer could not be loaded"
              error={primer.error}
              onRetry={() => void primer.refetch()}
            />
          ) : primer.isPending ? (
            <LoadingLines lines={10} className="max-w-measure" />
          ) : primer.data ? (
            <TrackFigures trackId={module.track.id}>
              <Prose>{primer.data}</Prose>
            </TrackFigures>
          ) : (
            <EmptyState title="No primer for this module">This module does not ship a primer yet.</EmptyState>
          )}
        </div>

        <nav
          aria-label="Module primer navigation"
          className="mt-12 flex items-center justify-between gap-6 border-t border-rule pt-6"
        >
          <AppLink
            to={routes.module(area.id, module.track.id)}
            tone="quiet"
            className="shrink-0 text-sm text-muted-foreground"
          >
            <ArrowLeft data-icon="inline-start" />
            Back to {module.track.title}
          </AppLink>
          {nextProblem ? (
            <span className="flex min-w-0 flex-col items-end text-right">
              <span className="text-xs text-muted-foreground">
                {isDone(nextProblem.status)
                  ? "First core problem"
                  : module.solved > 0
                    ? "Continue"
                    : "Start practicing"}
              </span>
              <AppLink
                to={routes.problem(nextProblem.id)}
                tone="quiet"
                className="justify-end text-right text-sm font-medium"
              >
                <ProblemTitle text={nextProblem.title} />
                <ArrowRight data-icon="inline-end" />
              </AppLink>
            </span>
          ) : null}
        </nav>
      </div>
    </Page>
  );
}

function PrimerScreen() {
  const { area: areaId, module: moduleId } = primerApi.useParams();
  return (
    <CurriculumGate>
      {(curriculum) => {
        const area = findArea(curriculum, areaId);
        if (!area) {
          return (
            <NotFound title="There is no such area">Nothing in the curriculum is called "{areaId}".</NotFound>
          );
        }
        const module = findModule(curriculum, areaId, moduleId);
        if (!module) {
          return (
            <NotFound title="There is no such module">
              {area.title} has no module called "{moduleId}".
            </NotFound>
          );
        }
        return <PrimerView curriculum={curriculum} area={area} module={module} />;
      }}
    </CurriculumGate>
  );
}

export const Route = createLazyRoute("/curriculum")({ component: CurriculumScreen });
export const AreaRoute = createLazyRoute("/curriculum/$area")({ component: AreaScreen });
export const ModuleRoute = createLazyRoute("/curriculum/$area/$module")({ component: ModuleScreen });
export const PrimerRoute = createLazyRoute("/curriculum/$area/$module/primer")({ component: PrimerScreen });
