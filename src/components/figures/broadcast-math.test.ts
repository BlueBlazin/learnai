import { describe, expect, it } from "vitest";
import { alignShapes, evaluateBroadcast, formatShape } from "./broadcast-math";

describe("formatShape", () => {
  it("formats 0D, 1D, and multi-D shapes like Python tuples", () => {
    expect(formatShape([])).toBe("()");
    expect(formatShape([3])).toBe("(3,)");
    expect(formatShape([3, 2, 4])).toBe("(3, 2, 4)");
  });
});

describe("alignShapes", () => {
  it("right-aligns shapes and pads the shorter one with implicit 1s on the left", () => {
    const res = alignShapes([3, 2, 4], [3], ["B", "T", "D"], ["B"]);
    expect(res.valid).toBe(false);
    expect(res.outShape).toBeNull();
    expect(res.axes.map((a) => [a.aSize, a.bSize, a.bImplicit, a.status])).toEqual([
      [3, 1, true, "stretch_b"],
      [2, 1, true, "stretch_b"],
      [4, 3, false, "mismatch"],
    ]);
  });

  it("stretches explicit size-1 axes along T and D when s has two trailing Nones", () => {
    const res = alignShapes([3, 2, 4], [3, 1, 1], ["B", "T", "D"], ["B", "1", "1"]);
    expect(res.valid).toBe(true);
    expect(res.outShape).toEqual([3, 2, 4]);
    expect(res.axes.map((a) => [a.status, a.bImplicit])).toEqual([
      ["match", false],
      ["stretch_b", false],
      ["stretch_b", false],
    ]);
  });

  it("flags semantic mismatch when B and D happen to share the same size", () => {
    const res = alignShapes([3, 2, 3], [3], ["B", "T", "D"], ["B"]);
    expect(res.valid).toBe(true);
    expect(res.outShape).toEqual([3, 2, 3]);
    expect(res.axes[2]?.semanticMismatch).toBe(true);
    expect(res.axes[0]?.semanticMismatch).toBe(false);
  });

  it("computes outer pairwise broadcast (3, 1, 2) x (1, 4, 2) -> (3, 4, 2)", () => {
    const res = alignShapes([3, 1, 2], [1, 4, 2], ["N", "1", "D"], ["1", "M", "D"]);
    expect(res.valid).toBe(true);
    expect(res.outShape).toEqual([3, 4, 2]);
    expect(res.axes.map((a) => a.status)).toEqual(["stretch_b", "stretch_a", "match"]);
    expect(res.axes.every((a) => !a.semanticMismatch)).toBe(true);
  });
});

describe("evaluateBroadcast presets", () => {
  it("diagnoses scale_rows raw, one-None, and two-None alignments", () => {
    const raw = evaluateBroadcast("scale_rows", "raw");
    expect(raw.outcome).toBe("error");
    expect(raw.outShape).toBeNull();

    const oneNone = evaluateBroadcast("scale_rows", "one_none");
    expect(oneNone.outcome).toBe("error");
    expect(oneNone.axes[1]?.status).toBe("mismatch");

    const twoNone = evaluateBroadcast("scale_rows", "two_none");
    expect(twoNone.outcome).toBe("ok");
    expect(twoNone.outShape).toEqual([3, 2, 4]);
    expect(twoNone.statusText).toBe("Aligns s with B");
  });

  it("diagnoses pairwise raw failure vs None-aligned success", () => {
    const raw = evaluateBroadcast("pairwise", "raw");
    expect(raw.outcome).toBe("error");
    expect(raw.axes[0]?.status).toBe("mismatch");

    const aligned = evaluateBroadcast("pairwise", "aligned");
    expect(aligned.outcome).toBe("ok");
    expect(aligned.outShape).toEqual([3, 4, 2]);
  });

  it("diagnoses the B == D silent trap and its fix", () => {
    const trap = evaluateBroadcast("silent_trap", "raw");
    expect(trap.outcome).toBe("silent_trap");
    expect(trap.outShape).toEqual([3, 2, 3]);
    expect(trap.statusText).toContain("Silent bug");

    const fixed = evaluateBroadcast("silent_trap", "two_none");
    expect(fixed.outcome).toBe("ok");
    expect(fixed.outShape).toEqual([3, 2, 3]);
    expect(fixed.statusText).toBe("Aligns s with B");
  });
});
