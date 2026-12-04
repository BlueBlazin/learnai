import { describe, expect, it } from "vitest";
import { analyzeBankAccess, physicalWord, swizzleOffset, TILE_DIM } from "./bank-conflicts-math";

describe("bank-conflicts math", () => {
  it("computes Swizzle<B, M, S> as an involution across the 32x32 tile", () => {
    expect(swizzleOffset(32, 5, 0, 5)).toBe(33);
    expect(swizzleOffset(101, 5, 0, 5)).toBe(102);
    expect(swizzleOffset(102, 5, 0, 5)).toBe(101);
    expect(swizzleOffset(128, 3, 4, 3)).toBe(144);

    for (let i = 0; i < TILE_DIM * TILE_DIM; i += 1) {
      const phys = swizzleOffset(i, 5, 0, 5);
      expect(swizzleOffset(phys, 5, 0, 5)).toBe(i);
    }

    expect(() => swizzleOffset(-1, 5, 0, 5)).toThrow(RangeError);
    expect(() => swizzleOffset(0, 5, 0, 4)).toThrow(RangeError);
  });

  it("shows a 32-way conflict on naive column reads and 1-way on row reads", () => {
    const col = analyzeBankAccess("naive", "col");
    expect(col.ways).toBe(32);
    expect(col.hottestBank).toBe(1);
    expect(col.bankHits[1]).toBe(32);
    expect(col.paddingWords).toBe(0);
    expect(col.row1Aligned16).toBe(true);

    const row = analyzeBankAccess("naive", "row");
    expect(row.ways).toBe(1);
    expect(row.bankHits.every((h) => h === 1)).toBe(true);
  });

  it("eliminates conflicts with +1 padding at the cost of 32 words and broken 16-byte row alignment", () => {
    const col = analyzeBankAccess("padded", "col");
    expect(col.ways).toBe(1);
    expect(col.bankHits.every((h) => h === 1)).toBe(true);
    expect(col.paddingWords).toBe(32);
    expect(col.row1ByteOffset).toBe(132);
    expect(col.row1Aligned16).toBe(false);

    const row = analyzeBankAccess("padded", "row");
    expect(row.ways).toBe(1);
    expect(row.lanes[0]?.bank).toBe(1);
    expect(row.lanes[1]?.bank).toBe(2);
  });

  it("eliminates conflicts with XOR Swizzle<5,0,5> with zero padding and 128-byte rows", () => {
    const col = analyzeBankAccess("swizzle", "col");
    expect(col.ways).toBe(1);
    expect(col.bankHits.every((h) => h === 1)).toBe(true);
    expect(col.paddingWords).toBe(0);
    expect(col.row1ByteOffset).toBe(128);
    expect(col.row1Aligned16).toBe(true);
    expect(col.lanes.slice(0, 4).map((l) => l.bank)).toEqual([1, 0, 3, 2]);

    const row = analyzeBankAccess("swizzle", "row");
    expect(row.ways).toBe(1);
    expect(row.lanes.slice(0, 4).map((l) => l.bank)).toEqual([1, 0, 3, 2]);
    expect(physicalWord(3, 5, "swizzle")).toBe(102);
  });
});
