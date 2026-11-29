/**
 * Gather (3D step reordering, expanded vs unexpanded index) and Scatter (`write_at`)
 * math behind the `gather-scatter` interactive figure, matching
 * `problems/tensors/gather-along-axis` and `problems/tensors/scatter-writes`.
 */

export type GatherScatterOp = "gather" | "scatter";

export type GatherExpansion = "expanded" | "unexpanded";

/** 3D input `x` of shape `(2, 3, 2)` where `x[b][t][d] = 100 * b + 10 * t + d`. */
export const GATHER_X: readonly (readonly (readonly number[])[])[] = [
  [
    [0, 1],
    [10, 11],
    [20, 21],
  ],
  [
    [100, 101],
    [110, 111],
    [120, 121],
  ],
];

/** Step permutation `perm` of shape `(2, 3)`. */
export const GATHER_PERM: readonly (readonly number[])[] = [
  [2, 0, 1],
  [0, 2, 1],
];

/** Target `x` of shape `(2, 4)` for `write_at`: `x[b][v] = 10 * b + v`. */
export const SCATTER_X: readonly (readonly number[])[] = [
  [0, 1, 2, 3],
  [10, 11, 12, 13],
];

/** Destination column indices `idx` of shape `(2, 2)`. */
export const SCATTER_IDX: readonly (readonly number[])[] = [
  [3, 0],
  [1, 2],
];

/** Replacement values `src` of shape `(2, 2)`. */
export const SCATTER_SRC: readonly (readonly number[])[] = [
  [900, 901],
  [910, 911],
];

export interface GatherResult {
  expansion: GatherExpansion;
  inputShape: readonly [number, number, number];
  indexShape: readonly [number, number, number];
  outputShape: readonly [number, number, number];
  /** `index[b][t][d]` — has `D = 2` when expanded, `D = 1` when unexpanded. */
  index: number[][][];
  /** `output[b][t][d] = x[b][index[b][t][d]][d]`. */
  output: number[][][];
  /** True when the unexpanded `(B, T, 1)` index drops feature `d = 1`. */
  dropsFeature: boolean;
}

/**
 * Simulate `torch.gather(x, dim=1, index)` for `reorder_steps` with either:
 * - `"expanded"`: `perm[:, :, None].expand(-1, -1, D)` -> shape `(B, T, D)`
 * - `"unexpanded"`: `perm[:, :, None]` -> shape `(B, T, 1)` (reads only `d = 0`!)
 */
export function computeGather3D(
  x: readonly (readonly (readonly number[])[])[] = GATHER_X,
  perm: readonly (readonly number[])[] = GATHER_PERM,
  expansion: GatherExpansion = "expanded",
): GatherResult {
  const bSize = x.length;
  const tSize = x[0]?.length ?? 0;
  const dFull = x[0]?.[0]?.length ?? 0;
  const dIdx = expansion === "expanded" ? dFull : 1;

  const index: number[][][] = [];
  const output: number[][][] = [];

  for (let b = 0; b < bSize; b += 1) {
    const idxRow: number[][] = [];
    const outRow: number[][] = [];
    for (let t = 0; t < tSize; t += 1) {
      const targetStep = perm[b]?.[t] ?? 0;
      const idxStep: number[] = [];
      const outStep: number[] = [];
      for (let d = 0; d < dIdx; d += 1) {
        idxStep.push(targetStep);
        outStep.push(x[b]?.[targetStep]?.[d] ?? 0);
      }
      idxRow.push(idxStep);
      outRow.push(outStep);
    }
    index.push(idxRow);
    output.push(outRow);
  }

  return {
    expansion,
    inputShape: [bSize, tSize, dFull],
    indexShape: [bSize, tSize, dIdx],
    outputShape: [bSize, tSize, dIdx],
    index,
    output,
    dropsFeature: dIdx < dFull,
  };
}

export interface ScatterResult {
  inputShape: readonly [number, number];
  indexShape: readonly [number, number];
  outputShape: readonly [number, number];
  /** Resulting `(B, V)` tensor after writing `src[b][k]` to `out[b][idx[b][k]]`. */
  output: number[][];
  /** For each `(b, v)`, the source slot `k` that wrote to it, or `null` if untouched. */
  writtenFrom: (number | null)[][];
}

/**
 * Simulate `write_at(x, idx, src)` along axis 1:
 * `out[b, idx[b, k]] = src[b, k]`, starting from a copy of `x`.
 */
export function computeScatter2D(
  x: readonly (readonly number[])[] = SCATTER_X,
  idx: readonly (readonly number[])[] = SCATTER_IDX,
  src: readonly (readonly number[])[] = SCATTER_SRC,
): ScatterResult {
  const bSize = x.length;
  const vSize = x[0]?.length ?? 0;
  const kSize = idx[0]?.length ?? 0;

  const output = x.map((row) => [...row]);
  const writtenFrom: (number | null)[][] = x.map((row) => row.map(() => null));

  for (let b = 0; b < bSize; b += 1) {
    const outRow = output[b];
    const fromRow = writtenFrom[b];
    if (!outRow || !fromRow) continue;
    for (let k = 0; k < kSize; k += 1) {
      const destCol = idx[b]?.[k] ?? 0;
      const value = src[b]?.[k] ?? 0;
      if (destCol >= 0 && destCol < vSize) {
        outRow[destCol] = value;
        fromRow[destCol] = k;
      }
    }
  }

  return {
    inputShape: [bSize, vSize],
    indexShape: [bSize, kSize],
    outputShape: [bSize, vSize],
    output,
    writtenFrom,
  };
}
