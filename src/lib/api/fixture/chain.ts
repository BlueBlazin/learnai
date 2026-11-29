import type { ChainPlace } from "../types";
import type { FixtureProblem } from "./catalog";
import type { FixtureTrack } from "./tracks";

/**
 * A small chain for component work: the library `tally`, four lessons, one
 * class that gains a method per lesson. It mirrors the judge's own fixture
 * chain (`python/tests/fixtures/chains`), cut down to what the UI states need:
 *
 *   Count   solved, with the learner's own code
 *   Total   untouched: it starts from the learner's accepted file of Count
 *   Mean    attempted: started from the course's version because Total is not
 *           solved, and its file breaks `total`, so a submit fails the row of
 *           the earlier lesson Total
 *   Spread  adopted: the lesson's piece was taken from the reference
 *
 * The merges here (`seedFrom`, `adoptInto`, `blankIn`) stand in for
 * `learnai chain seed|adopt|blank`. They know only this one class.
 */
export const CHAIN_ID = "tally";
export const CHAIN_TRACK_ID = "counting";

interface Method {
  lesson: string;
  name: string;
  signature: string;
  doc: string;
  body: string[];
}

const METHODS: Method[] = [
  {
    lesson: "tally-count",
    name: "__init__",
    signature: "def __init__(self, values=()):",
    doc: "Keep a copy of ``values``.",
    body: ["self.values = list(values)"],
  },
  {
    lesson: "tally-count",
    name: "count",
    signature: "def count(self):",
    doc: "How many values there are.",
    body: ["return len(self.values)"],
  },
  {
    lesson: "tally-total",
    name: "total",
    signature: "def total(self):",
    doc: "The sum of the values, exactly rounded.",
    body: ["return math.fsum(self.values)"],
  },
  {
    lesson: "tally-mean",
    name: "mean",
    signature: "def mean(self):",
    doc: "The mean of the values; 0.0 when there are none.",
    body: ["return self.total() / self.count() if self.values else 0.0"],
  },
  {
    lesson: "tally-spread",
    name: "spread",
    signature: "def spread(self):",
    doc: "The largest value minus the smallest; 0.0 when there are none.",
    body: ["return max(self.values) - min(self.values) if self.values else 0.0"],
  },
];

const LESSONS = [
  { id: "tally-count", title: "Count", cases: ["counts three values", "counts nothing"] },
  { id: "tally-total", title: "Total", cases: ["adds three values", "adds nothing", "adds exactly"] },
  { id: "tally-mean", title: "Mean", cases: ["the mean of three values", "the mean of nothing"] },
  { id: "tally-spread", title: "Spread", cases: ["the spread of three values", "the spread of one value"] },
] as const;

const HEADER =
  '"""tally: a small library of counted numbers."""\n\nimport math\n\n\nclass Tally:\n    """A list of numbers."""\n';

function block(method: Method, body: string[] = method.body): string {
  return [
    `    ${method.signature}`,
    `        """${method.doc}"""`,
    ...body.map((line) => `        ${line}`),
  ].join("\n");
}

const stub = (method: Method) => block(method, ["raise NotImplementedError"]);

function lessonIndex(lesson: string): number {
  const index = LESSONS.findIndex((candidate) => candidate.id === lesson);
  if (index === -1) throw new Error(`no chain has a lesson '${lesson}'`);
  return index;
}

const methodsOf = (lesson: string) => METHODS.filter((method) => method.lesson === lesson);

/** The library up to and including `lesson`; the methods in `stubbed` are stubs. */
function library(
  lesson: string,
  stubbed: (method: Method) => boolean,
  own: Record<string, string[]> = {},
): string {
  const upTo = lessonIndex(lesson);
  const blocks = METHODS.filter((method) => lessonIndex(method.lesson) <= upTo).map((method) =>
    stubbed(method) ? stub(method) : block(method, own[method.name]),
  );
  return `${HEADER}\n${blocks.join("\n\n")}\n`;
}

const reference = (lesson: string) => library(lesson, () => false);
const starter = (lesson: string) => library(lesson, (method) => method.lesson === lesson);

/** The learner's own accepted file of Count: a loop where the reference calls `len`. */
export const OWN_COUNT = library("tally-count", () => false, {
  count: ["n = 0", "for _ in self.values:", "    n += 1", "return n"],
});

/** The learner's file of Mean: `mean` is written, and `total` now skips the first value. */
const BROKEN_MEAN = library("tally-mean", () => false, {
  total: ["return math.fsum(self.values[1:])"],
});

/** Whether a file breaks the cases of an earlier lesson: its regression row then fails. */
const BREAKS: Record<string, { pattern: RegExp; case: string; message: string; detail: string }> = {
  "tally-total": {
    pattern: /self\.values\[1:\]/,
    case: "adds three values",
    message: "total() of [1.0, 2.0, 3.5]: expected 6.5, got 5.5; total adds every value",
    detail: "tally([1.0, 2.0, 3.5]).total()\n  expected  6.5\n  got       5.5",
  },
};

/** What the row of the earlier lesson `lesson` finds in `code`. */
export function regressionOf(lesson: string, code: string) {
  const total = LESSONS[lessonIndex(lesson)]?.cases.length ?? 0;
  const broken = BREAKS[lesson];
  if (!broken?.pattern.test(code)) return { total, failure: null };
  return { total, failure: broken };
}

/** The lines of `name`'s definition in `code`: from its `def` up to the next definition. */
function span(lines: string[], name: string): [number, number] | null {
  const start = lines.findIndex((line) => line.startsWith(`    def ${name}(`));
  if (start === -1) return null;
  let end = lines.findIndex((line, index) => index > start && /^( {4}def |\S)/.test(line));
  if (end === -1) end = lines.length;
  while (end > start && lines[end - 1]?.trim() === "") end -= 1;
  return [start, end];
}

function replaceOrAppend(code: string, method: Method, text: string): { code: string; replaced: boolean } {
  const lines = code.replace(/\n+$/, "").split("\n");
  const at = span(lines, method.name);
  if (at) {
    lines.splice(at[0], at[1] - at[0], ...text.split("\n"));
    return { code: `${lines.join("\n")}\n`, replaced: true };
  }
  return { code: `${lines.join("\n")}\n\n${text}\n`, replaced: false };
}

/** `learnai chain seed`: `base` with the stubs of `lesson` added at the end of the class. */
export function seedFrom(base: string, lesson: string): string {
  let code = base;
  for (const method of methodsOf(lesson)) {
    const lines = code.split("\n");
    if (!span(lines, method.name)) code = replaceOrAppend(code, method, stub(method)).code;
  }
  return code;
}

/** `learnai chain adopt`: `file` with the definitions of `lesson` replaced by the reference's. */
export function adoptInto(
  file: string,
  lesson: string,
): { code: string; replaced: string[]; inserted: string[] } {
  let code = file;
  const replaced: string[] = [];
  const inserted: string[] = [];
  for (const method of methodsOf(lesson)) {
    const next = replaceOrAppend(code, method, block(method));
    code = next.code;
    (next.replaced ? replaced : inserted).push(`Tally.${method.name}`);
  }
  return { code, replaced, inserted };
}

/** `learnai chain blank`: `file` with the bodies of the pieces of `lesson` replaced by stubs. */
export function blankIn(file: string, lesson: string): string {
  let code = file;
  for (const method of methodsOf(lesson)) code = replaceOrAppend(code, method, stub(method)).code;
  return code;
}

export const CHAIN_TRACK: FixtureTrack = {
  id: CHAIN_TRACK_ID,
  title: "Counting",
  description:
    "A fixture module whose lessons build one library file, tally, a method at a time. Each lesson starts from the file of the one before.",
  order: 16,
  core: LESSONS.map((lesson) => lesson.id),
  filler: [],
};

function place(index: number): ChainPlace {
  const lesson = LESSONS[index];
  return {
    id: CHAIN_ID,
    position: index + 1,
    length: LESSONS.length,
    previous: LESSONS[index - 1]?.id ?? null,
    pieces: [...(index === 0 ? ["Tally"] : []), ...methodsOf(lesson?.id ?? "").map((m) => `Tally.${m.name}`)],
    extends: [],
  };
}

function statement(index: number): string {
  const lesson = LESSONS[index];
  const names = methodsOf(lesson?.id ?? "").map((method) => `\`Tally.${method.name}\``);
  return [
    `Write ${names.join(" and ")} in your \`tally\` library.`,
    "",
    "The docstring of each stub in the editor states what it must do. Everything else in the file is the library so far and stays as it is.",
    "",
    "This is a fixture lesson: it exists so the chain states of the workspace can be seen without the real judge.",
  ].join("\n");
}

/** What each lesson's seeded state is; see the module comment. */
const SEEDED: Record<string, Pick<FixtureProblem, "seedStatus" | "savedTemplate">> = {
  "tally-count": { seedStatus: "solved", savedTemplate: OWN_COUNT },
  "tally-total": { seedStatus: "todo", savedTemplate: null },
  "tally-mean": { seedStatus: "attempted", savedTemplate: BROKEN_MEAN },
  "tally-spread": { seedStatus: "adopted", savedTemplate: reference("tally-spread") },
};

export const CHAIN_PROBLEMS: FixtureProblem[] = LESSONS.map((lesson, index) => ({
  meta: {
    id: lesson.id,
    title: lesson.title,
    track: CHAIN_TRACK_ID,
    order: (index + 1) * 10,
    difficulty: "easy",
    level: 1,
    frameworks: ["python"],
    judges: ["numeric"],
    tags: ["from-scratch"],
    prerequisites: index === 0 ? [] : [LESSONS[index - 1]?.id ?? ""],
    requires: "cpu",
    assets: [],
    chain: place(index),
  },
  statement: statement(index),
  hints: [
    "Read the docstring of the stub: it is the contract.",
    "The methods of the earlier lessons are yours to call.",
  ],
  editorial: `The reference for *${lesson.title}* is one line. This editorial is a fixture placeholder.\n\n## In the wild\n\nA fixture has no counterpart in a real library.`,
  entry: ["Tally"],
  timeLimitS: 10,
  assets: {},
  cases: [...lesson.cases.map((name) => ({ name, public: true })), { name: "Hidden case 1", public: false }],
  starterTemplate: starter(lesson.id),
  referenceTemplate: reference(lesson.id),
  scenario: "accepted",
  seedSolved: SEEDED[lesson.id]?.seedStatus === "solved" ? ["python"] : [],
  ...(SEEDED[lesson.id] ?? { seedStatus: "todo", savedTemplate: null }),
}));

/** The titles of the chain's lessons, by id, for the names of regression rows. */
export const CHAIN_TITLES: Record<string, string> = Object.fromEntries(
  LESSONS.map((lesson) => [lesson.id, lesson.title]),
);
