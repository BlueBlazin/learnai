import { describe, expect, it } from "vitest";
import type { CaseResult, SolutionSeed } from "@/lib/api";
import { firstStub, lessonPlace, regressionRow, regressionTitle, seedSummary } from "./chain";

const LIBRARY = `"""tally: a small library."""

import math

LIMIT = 1000


class Tally:
    """A list of numbers."""

    def __init__(self, values=()):
        """Keep a copy."""
        self.values = list(values)

    def count(self):
        """How many values there are."""
        raise NotImplementedError

    @property
    def total(self):
        """The sum of the values,
        exactly rounded."""
        raise NotImplementedError


def tally(*values):
    """A Tally of the arguments."""
    raise NotImplementedError


def helper(values):
    if not values:
        raise NotImplementedError
    return values
`;

describe("firstStub", () => {
  it("finds the first stub among the lesson's names, with the line of its def", () => {
    // Both are stubs; the lesson owns only `total`, so `count` above it is passed over.
    expect(firstStub(LIBRARY, ["Tally.total"])).toEqual({ top: 20, cursor: 23 });
    expect(firstStub(LIBRARY, ["Tally.count", "Tally.total"])).toEqual({ top: 15, cursor: 17 });
  });

  it("tells a method from a module-level function of the same lesson", () => {
    expect(firstStub(LIBRARY, ["tally"])).toEqual({ top: 26, cursor: 28 });
    // A method name without its class is not the method.
    expect(firstStub(LIBRARY, ["count"])).toBeNull();
  });

  it("is null when the lesson's functions are written, or the file has none of them", () => {
    expect(firstStub(LIBRARY, ["Tally.__init__"])).toBeNull();
    expect(firstStub(LIBRARY, ["Tally.mean"])).toBeNull();
    expect(firstStub("", ["tally"])).toBeNull();
  });

  it("does not take a guarded raise inside a written function for a stub of another", () => {
    // `helper` raises under an `if`: it is its own body, deeper than a stub's, and still its own.
    expect(firstStub(LIBRARY, ["helper"])).toEqual({ top: 31, cursor: 33 });
    expect(firstStub(LIBRARY, ["tally", "helper"])).toEqual({ top: 26, cursor: 28 });
  });
});

describe("seedSummary", () => {
  const seed = (patch: Partial<SolutionSeed>): SolutionSeed => ({
    origin: "own",
    previous: "tally-count",
    notes: [],
    error: null,
    ...patch,
  });

  it("says which of the two starts a lesson had, with the previous lesson's number", () => {
    expect(seedSummary(seed({}), { position: 2 })).toEqual({
      kind: "own",
      previous: "tally-count",
      number: 1,
    });
    expect(seedSummary(seed({ origin: "course" }), { position: 3 })).toEqual({
      kind: "course",
      previous: "tally-count",
      number: 2,
    });
  });

  it("has nothing to say without a seed or for the first lesson", () => {
    expect(seedSummary(undefined, { position: 2 })).toBeNull();
    expect(seedSummary(seed({ origin: "course", previous: null }), { position: 1 })).toBeNull();
  });

  it("gives the reason when the learner's own file could not be used", () => {
    expect(
      seedSummary(seed({ origin: "course", error: "the file does not parse" }), { position: 2 }),
    ).toEqual({
      kind: "failed",
      previous: "tally-count",
      number: 1,
      reason: "the file does not parse",
    });
  });

  it("knows a review that starts from the blanked file", () => {
    expect(seedSummary(seed({ origin: "blanked", previous: null }), { position: 2 })).toEqual({
      kind: "blanked",
    });
  });
});

describe("regression rows", () => {
  const result = (patch: Partial<CaseResult>): CaseResult => ({
    id: "regression:tally-count",
    status: "fail",
    durationMs: 4,
    message: null,
    detail: null,
    stdout: "",
    metrics: [],
    ...patch,
  });

  it("shows the failing case's name apart from its message", () => {
    const row = regressionRow(
      "tally-count",
      result({
        message: "counts repeats: count: got 1, expected 2",
        regression: {
          lesson: "tally-count",
          total: 3,
          passed: 1,
          failedCase: { id: "repeats", name: "counts repeats" },
        },
      }),
    );
    expect(row).toEqual({
      lesson: "tally-count",
      failedCase: "counts repeats",
      message: "count: got 1, expected 2",
    });
  });

  it("leaves the message as it is when the judge did not say which case", () => {
    // The judge was killed at the time limit: no `regression` on the result.
    const killed = regressionRow(
      "tally-count",
      result({ status: "timeout", message: "exceeded the time limit" }),
    );
    expect(killed).toEqual({ lesson: "tally-count", failedCase: null, message: "exceeded the time limit" });
    expect(regressionRow("tally-count", null)).toEqual({
      lesson: "tally-count",
      failedCase: null,
      message: null,
    });
  });

  it("titles a row by the lesson, falling back to the name the judge gave it", () => {
    expect(regressionTitle("earlier lesson: Count", "Count things")).toBe("Count things");
    expect(regressionTitle("earlier lesson: Count", undefined)).toBe("Count");
  });

  it("writes a lesson's place", () => {
    expect(lessonPlace({ position: 2, length: 16 })).toBe("Lesson 2 of 16");
  });
});
