import type { CaseResult, ChainPlace, SolutionSeed } from "@/lib/api";

/** "Lesson 2 of 16": where a chain lesson sits in its chain. */
export function lessonPlace(chain: Pick<ChainPlace, "position" | "length">): string {
  return `Lesson ${chain.position} of ${chain.length}`;
}

/** Where the editor opens a chain lesson: 1-based lines. */
export interface StubPosition {
  /** The line of the stub's `def`, which is where reading starts. */
  top: number;
  /** The line of its `raise NotImplementedError`, which is where writing starts. */
  cursor: number;
}

/**
 * The first stub of a lesson in a library file: the first function among
 * `names` whose body is `raise NotImplementedError`. Names are written as the
 * chain's manifest writes them: `tensor` for a module-level function,
 * `Tensor.permute` for a method. Null when the file has no such stub (the
 * lesson's functions are already written).
 *
 * Works on the layout the chain tools produce: definitions at the module level
 * and one class level, four-space indentation. A stub belongs to the nearest
 * `def` above it.
 */
export function firstStub(code: string, names: readonly string[]): StubPosition | null {
  const wanted = new Set(names);
  let owner: string | null = null;
  let current: { name: string; line: number; indent: number } | null = null;
  const lines = code.split("\n");
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index] ?? "";
    if (line.trim() === "") continue;
    const indent = line.length - line.trimStart().length;
    const classMatch = /^class\s+([A-Za-z_]\w*)/.exec(line);
    if (classMatch) {
      owner = classMatch[1] ?? null;
      current = null;
      continue;
    }
    const defMatch = /^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)/.exec(line);
    if (defMatch?.[1]) {
      if (indent === 0) owner = null;
      current = {
        name: owner && indent > 0 ? `${owner}.${defMatch[1]}` : defMatch[1],
        line: index + 1,
        indent,
      };
      continue;
    }
    // A statement back at the module level ends the class and the function above it.
    if (indent === 0 && !line.startsWith("@") && !line.startsWith("#") && !line.startsWith(")")) {
      owner = null;
      current = null;
      continue;
    }
    if (current && indent > current.indent && line.trim() === "raise NotImplementedError") {
      if (wanted.has(current.name)) return { top: current.line, cursor: index + 1 };
    }
  }
  return null;
}

/** What the line beside the editor says about how a chain lesson's file was started. */
export type SeedSummary =
  /** The file continues the learner's accepted file of the previous lesson. */
  | { kind: "own"; previous: string; number: number | null }
  /** The previous lesson is not solved: the file is the course's library up to there. */
  | { kind: "course"; previous: string; number: number | null }
  /** The learner's file could not be used; `reason` says why. */
  | { kind: "failed"; previous: string | null; number: number | null; reason: string }
  /** A review: the accepted file of this lesson with its piece blanked. */
  | { kind: "blanked" };

/**
 * Reads a seed for display. Null when there is nothing to say: no seed, or the
 * first lesson of a chain, whose file is simply its starter.
 */
export function seedSummary(
  seed: SolutionSeed | undefined,
  chain: Pick<ChainPlace, "position"> | undefined,
): SeedSummary | null {
  if (!seed) return null;
  const number = chain && chain.position > 1 ? chain.position - 1 : null;
  if (seed.error !== null) {
    return { kind: "failed", previous: seed.previous, number, reason: seed.error };
  }
  if (seed.origin === "blanked") return { kind: "blanked" };
  if (seed.previous === null) return null;
  return { kind: seed.origin, previous: seed.previous, number };
}

/** "Lesson 2", or "the previous lesson" when its number is not known. */
export function lessonName(number: number | null): string {
  return number === null ? "the previous lesson" : `Lesson ${number}`;
}

/** What a regression row shows: one earlier lesson of the chain, judged against the same file. */
export interface RegressionRow {
  /** The earlier lesson's problem id. */
  lesson: string;
  /** The name of the case the row stopped at, when it did not pass and the judge said which. */
  failedCase: string | null;
  /** That case's message, without the case name the judge puts in front of it. */
  message: string | null;
}

/**
 * Reads a regression row. The judge writes a failed row's message as
 * `<case name>: <the case's message>`; the name is shown apart, so it is taken
 * off the front here.
 */
export function regressionRow(lesson: string, result: CaseResult | null): RegressionRow {
  const failedCase = result?.regression?.failedCase?.name ?? null;
  const message = result?.message ?? null;
  const prefix = failedCase === null ? null : `${failedCase}: `;
  return {
    lesson,
    failedCase,
    message:
      message !== null && prefix !== null && message.startsWith(prefix)
        ? message.slice(prefix.length)
        : message,
  };
}

/** The lesson's title for a row: from the catalog, else from the name the judge gave the row. */
export function regressionTitle(name: string, title: string | undefined): string {
  return title ?? name.replace(/^earlier lesson:\s*/i, "");
}
