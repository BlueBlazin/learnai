import { describe, expect, it } from "vitest";
import {
  computeGather3D,
  computeScatter2D,
  GATHER_PERM,
  GATHER_X,
  SCATTER_IDX,
  SCATTER_SRC,
  SCATTER_X,
} from "./gather-math";

describe("computeGather3D", () => {
  it("reorders steps while keeping full feature vectors when index is expanded to (2, 3, 2)", () => {
    const res = computeGather3D(GATHER_X, GATHER_PERM, "expanded");
    expect(res.inputShape).toEqual([2, 3, 2]);
    expect(res.indexShape).toEqual([2, 3, 2]);
    expect(res.outputShape).toEqual([2, 3, 2]);
    expect(res.dropsFeature).toBe(false);
    expect(res.index[0]).toEqual([
      [2, 2],
      [0, 0],
      [1, 1],
    ]);
    expect(res.output).toEqual([
      [
        [20, 21],
        [0, 1],
        [10, 11],
      ],
      [
        [100, 101],
        [120, 121],
        [110, 111],
      ],
    ]);
  });

  it("drops feature d=1 when index is left unexpanded at (2, 3, 1)", () => {
    const res = computeGather3D(GATHER_X, GATHER_PERM, "unexpanded");
    expect(res.indexShape).toEqual([2, 3, 1]);
    expect(res.outputShape).toEqual([2, 3, 1]);
    expect(res.dropsFeature).toBe(true);
    expect(res.output).toEqual([
      [[20], [0], [10]],
      [[100], [120], [110]],
    ]);
  });
});

describe("computeScatter2D", () => {
  it("writes src[b, k] into out[b, idx[b, k]] and preserves untouched columns", () => {
    const res = computeScatter2D(SCATTER_X, SCATTER_IDX, SCATTER_SRC);
    expect(res.inputShape).toEqual([2, 4]);
    expect(res.indexShape).toEqual([2, 2]);
    expect(res.outputShape).toEqual([2, 4]);
    expect(res.output).toEqual([
      [901, 1, 2, 900],
      [10, 910, 911, 13],
    ]);
    expect(res.writtenFrom).toEqual([
      [1, null, null, 0],
      [null, 0, 1, null],
    ]);
  });

  it("does not mutate the input tensor x", () => {
    const snapshot = SCATTER_X.map((row) => [...row]);
    computeScatter2D(SCATTER_X, SCATTER_IDX, SCATTER_SRC);
    expect(SCATTER_X).toEqual(snapshot);
  });
});
