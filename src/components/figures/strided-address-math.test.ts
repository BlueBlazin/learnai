import { describe, expect, it } from "vitest";
import { addressOf, computeStridedView, STORAGE_LENGTH, STRIDED_PRESETS } from "./strided-address-math";

describe("addressOf", () => {
  it("computes offset + i*s0 + j*s1", () => {
    expect(addressOf(1, [6, 2], 0, 0)).toBe(1);
    expect(addressOf(1, [6, 2], 1, 2)).toBe(11);
    expect(addressOf(2, [0, 1], 2, 1)).toBe(3);
  });
});

describe("computeStridedView", () => {
  it("matches the dyad-storage-and-strides example for sliced offset + gap", () => {
    const state = computeStridedView("sliced", 1, 2);
    expect(state.grid.map((row) => row.map((cell) => cell.address))).toEqual([
      [1, 3, 5],
      [7, 9, 11],
    ]);
    expect(state.terms).toMatchObject({
      offset: 1,
      rowTerm: 6,
      colTerm: 4,
      afterRow: 7,
      address: 11,
      formula: "1 + 1·6 + 2·2 = 11",
    });
    expect(state.isContiguous).toBe(false);
    expect(state.hasAliasing).toBe(false);
  });

  it("identifies contiguous layout and coverage counts", () => {
    const state = computeStridedView("contiguous", 0, 2);
    expect(state.isContiguous).toBe(true);
    expect(state.hasAliasing).toBe(false);
    expect(state.terms.address).toBe(2);
    expect(state.coveredCounts).toEqual([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]);
  });

  it("detects aliasing when stride 0 broadcasts a row", () => {
    const state = computeStridedView("broadcast", 2, 1);
    expect(state.isContiguous).toBe(false);
    expect(state.hasAliasing).toBe(true);
    expect(state.terms.rowTerm).toBe(0);
    expect(state.terms.address).toBe(3);
    expect(state.coveredCounts[2]).toBe(3);
    expect(state.coveredCounts[3]).toBe(3);
    expect(state.coveredCounts[4]).toBe(3);
  });

  it("clamps out-of-range coordinates to the preset shape", () => {
    const state = computeStridedView("transposed", 9, -4);
    expect(state.i).toBe(2);
    expect(state.j).toBe(0);
    expect(state.terms.address).toBe(2);
  });

  it("keeps every cell of every preset inside the 12-cell storage", () => {
    for (const preset of STRIDED_PRESETS) {
      const state = computeStridedView(preset.id, 0, 0);
      for (const row of state.grid) {
        for (const cell of row) {
          expect(cell.address).toBeGreaterThanOrEqual(0);
          expect(cell.address).toBeLessThan(STORAGE_LENGTH);
        }
      }
    }
  });
});
