import { describe, expect, it } from "vitest";
import { computeReshape, FLAT_MEMORY, geometricPatchOf, isContiguousRun } from "./reshape-math";

describe("geometricPatchOf", () => {
  it("assigns the four 2x2 quadrants of 0..15 to patches 0, 1, 2, 3", () => {
    expect([0, 1, 4, 5].map(geometricPatchOf)).toEqual([0, 0, 0, 0]);
    expect([2, 3, 6, 7].map(geometricPatchOf)).toEqual([1, 1, 1, 1]);
    expect([8, 9, 12, 13].map(geometricPatchOf)).toEqual([2, 2, 2, 2]);
    expect([10, 11, 14, 15].map(geometricPatchOf)).toEqual([3, 3, 3, 3]);
  });
});

describe("isContiguousRun", () => {
  it("detects contiguous vs strided slices of flat memory", () => {
    expect(isContiguousRun([0, 1, 2, 3])).toBe(true);
    expect(isContiguousRun([0, 1, 4, 5])).toBe(false);
    expect(isContiguousRun([0, 4, 8, 12])).toBe(false);
  });
});

describe("computeReshape", () => {
  it("keeps flat order 0..15 for original and naive reshape, splitting 2x2 patches", () => {
    const naive = computeReshape("naive_reshape");
    expect(naive.outputRows).toEqual([
      [0, 1, 2, 3],
      [4, 5, 6, 7],
      [8, 9, 10, 11],
      [12, 13, 14, 15],
    ]);
    expect(naive.traversalOrder).toEqual(FLAT_MEMORY);
    expect(naive.preservesFlatOrder).toBe(true);
    expect(naive.allRowsPurePatches).toBe(false);
    expect(naive.rowsContiguousInMemory).toBe(true);
    expect(naive.rowPatches[0]).toEqual([0, 0, 1, 1]);
  });

  it("produces pure 2x2 patches for reshape(2,2,2,2).transpose(1,2).reshape(4,4)", () => {
    const patched = computeReshape("patchify");
    expect(patched.outputRows).toEqual([
      [0, 1, 4, 5],
      [2, 3, 6, 7],
      [8, 9, 12, 13],
      [10, 11, 14, 15],
    ]);
    expect(patched.traversalOrder).toEqual([0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]);
    expect(patched.preservesFlatOrder).toBe(false);
    expect(patched.allRowsPurePatches).toBe(true);
    expect(patched.rowsContiguousInMemory).toBe(false);
    expect(patched.rowPatches).toEqual([
      [0, 0, 0, 0],
      [1, 1, 1, 1],
      [2, 2, 2, 2],
      [3, 3, 3, 3],
    ]);
  });

  it("reads column-major with stride 4 for transpose(0, 1)", () => {
    const tr = computeReshape("transpose");
    expect(tr.outputRows).toEqual([
      [0, 4, 8, 12],
      [1, 5, 9, 13],
      [2, 6, 10, 14],
      [3, 7, 11, 15],
    ]);
    expect(tr.preservesFlatOrder).toBe(false);
    expect(tr.allRowsPurePatches).toBe(false);
    expect(tr.rowsContiguousInMemory).toBe(false);
  });

  it("every mode is a permutation of all 16 elements 0..15", () => {
    for (const mode of ["original", "naive_reshape", "patchify", "transpose"] as const) {
      const res = computeReshape(mode);
      expect([...res.traversalOrder].sort((a, b) => a - b)).toEqual(FLAT_MEMORY);
    }
  });
});
