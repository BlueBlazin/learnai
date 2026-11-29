import { describe, expect, it } from "vitest";
import {
  computeIndexing,
  formatCoordValue,
  formatIndexFormula,
  SOURCE_MATRIX,
  sourceReadCounts,
} from "./indexing-math";

describe("SOURCE_MATRIX", () => {
  it("encodes 10*i + j for every entry in the 3x4 grid", () => {
    expect(SOURCE_MATRIX).toHaveLength(3);
    SOURCE_MATRIX.forEach((row, i) => {
      expect(row).toHaveLength(4);
      row.forEach((val, j) => {
        expect(val).toBe(10 * i + j);
      });
    });
  });

  it("formats single-digit coordinates with a leading zero", () => {
    expect(formatCoordValue(0)).toBe("00");
    expect(formatCoordValue(3)).toBe("03");
    expect(formatCoordValue(23)).toBe("23");
  });
});

describe("computeIndexing contrasting cases", () => {
  it("pairs rows=[2, 0] with cols=[3, 1] into a 1D vector [23, 1]", () => {
    const spec = computeIndexing("paired");
    expect(spec.outShape).toEqual([2]);
    expect(spec.outRank).toBe(1);
    expect(spec.grid[0]?.map((c) => c.value)).toEqual([23, 1]);
    expect(spec.grid[0]?.map((c) => [c.srcRow, c.srcCol])).toEqual([
      [2, 3],
      [0, 1],
    ]);
    expect(formatIndexFormula(spec, spec.grid[0]?.[0] as (typeof spec.grid)[0][0])).toBe(
      "out[0] = x[2, 3] = 23",
    );
  });

  it("crosses rows[:, None] with cols[None, :] into a (2, 2) block [[23, 21], [3, 1]]", () => {
    const spec = computeIndexing("outer");
    expect(spec.outShape).toEqual([2, 2]);
    expect(spec.outRank).toBe(2);
    expect(spec.grid.map((row) => row.map((c) => c.value))).toEqual([
      [23, 21],
      [3, 1],
    ]);
    expect(formatIndexFormula(spec, spec.grid[1]?.[0] as (typeof spec.grid)[0][0])).toBe(
      "out[1, 0] = x[0, 3] = 03",
    );
  });

  it("applies cols=[3, 1] to every row in x[:, cols] for shape (3, 2)", () => {
    const spec = computeIndexing("slice");
    expect(spec.outShape).toEqual([3, 2]);
    expect(spec.grid.map((row) => row.map((c) => c.value))).toEqual([
      [3, 1],
      [13, 11],
      [23, 21],
    ]);
  });

  it("selects per-row columns [[3, 1], [0, 2], [2, 2]] including repeated indices", () => {
    const spec = computeIndexing("per_row");
    expect(spec.outShape).toEqual([3, 2]);
    expect(spec.grid.map((row) => row.map((c) => c.value))).toEqual([
      [3, 1],
      [10, 12],
      [22, 22],
    ]);
    const counts = sourceReadCounts(spec);
    expect(counts[2]?.[2]).toBe(2);
    expect(counts[0]?.[0]).toBe(0);
  });
});
