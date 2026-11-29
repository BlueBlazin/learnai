/**
 * Row-major memory order, `reshape`, `transpose`, and `patchify` math behind
 * the `reshape-strides` interactive figure, matching
 * `problems/tensors/reshape-and-memory-order`.
 */

export type ReshapeModeId = "original" | "naive_reshape" | "patchify" | "transpose";

export const GRID_SIZE = 4;
export const PATCH_SIZE = 2;

/** Original 4x4 image containing values `0..15` in row-major order. */
export const SOURCE_IMAGE: readonly (readonly number[])[] = [
  [0, 1, 2, 3],
  [4, 5, 6, 7],
  [8, 9, 10, 11],
  [12, 13, 14, 15],
];

/** Flat 1D row-major storage order of `SOURCE_IMAGE`: `[0, 1, ..., 15]`. */
export const FLAT_MEMORY: readonly number[] = Array.from({ length: GRID_SIZE * GRID_SIZE }, (_, i) => i);

/**
 * Which geometric 2x2 patch (0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right)
 * a pixel `value` (in 0..15) belongs to in the original 4x4 image.
 */
export function geometricPatchOf(value: number): number {
  const row = Math.floor(value / GRID_SIZE);
  const col = value % GRID_SIZE;
  const patchRow = Math.floor(row / PATCH_SIZE);
  const patchCol = Math.floor(col / PATCH_SIZE);
  return patchRow * (GRID_SIZE / PATCH_SIZE) + patchCol;
}

export interface ReshapeResult {
  id: ReshapeModeId;
  label: string;
  expression: string;
  /** The 4 output rows of shape `(4, 4)`. */
  outputRows: number[][];
  /** The 16 values in the order this view traverses them. */
  traversalOrder: number[];
  /** Geometric patch id (0..3) of each element in `outputRows`. */
  rowPatches: number[][];
  /** True when the flat traversal order equals `0..15` (pure reshape without axis swap). */
  preservesFlatOrder: boolean;
  /** True when every output row contains all 4 elements of a single 2x2 geometric patch. */
  allRowsPurePatches: boolean;
  /** True when each individual row is contiguous in 1D flat memory. */
  rowsContiguousInMemory: boolean;
  /** Short badge for each output row (e.g., `"pure patch"`, `"mixed"`, `"col 0"`). */
  rowTag: (rowIndex: number) => string;
  /** Concise note explaining why the output looks this way. */
  note: string;
}

/** True if `values` are consecutive integers `[k, k+1, ...]` in 1D flat memory. */
export function isContiguousRun(values: readonly number[]): boolean {
  for (let i = 1; i < values.length; i += 1) {
    if ((values[i] ?? 0) !== (values[i - 1] ?? 0) + 1) return false;
  }
  return values.length > 0;
}

/** Compute the `(4, 4)` output rows and flat traversal order for one operation. */
export function computeReshape(mode: ReshapeModeId): ReshapeResult {
  let outputRows: number[][];
  let label: string;
  let expression: string;
  let note: string;
  let rowTag: (rowIndex: number) => string;

  if (mode === "original") {
    outputRows = SOURCE_IMAGE.map((row) => [...row]);
    label = "Original (4, 4)";
    expression = "x";
    note = "Row-major storage reads left to right, then top to bottom: 0..15.";
    rowTag = (r) => `row ${r}`;
  } else if (mode === "naive_reshape") {
    // reshape preserves flat memory order 0..15 and only redraws boundaries every 4 elements.
    outputRows = Array.from({ length: 4 }, (_, r) => FLAT_MEMORY.slice(r * 4, (r + 1) * 4));
    label = "Naive reshape(4, 4)";
    expression = "x.reshape(4, 4)";
    note = "reshape never reorders elements: row 0 spans two 2×2 patches (0, 1 and 2, 3).";
    rowTag = () => "mixed";
  } else if (mode === "patchify") {
    // True 4D split (2, 2, 2, 2) -> transpose(1, 2) -> reshape(4, 4):
    // out[i*2 + j, u*2 + v] = x[i*2 + u, j*2 + v]
    outputRows = [];
    for (let pi = 0; pi < 2; pi += 1) {
      for (let pj = 0; pj < 2; pj += 1) {
        const patch: number[] = [];
        for (let u = 0; u < 2; u += 1) {
          for (let v = 0; v < 2; v += 1) {
            patch.push(SOURCE_IMAGE[pi * 2 + u]?.[pj * 2 + v] ?? 0);
          }
        }
        outputRows.push(patch);
      }
    }
    label = "Patchify (transpose)";
    expression = "x.reshape(2,2,2,2).transpose(1,2).reshape(4,4)";
    note = "Swapping axes 1 and 2 groups in-patch rows together: each row is one 2×2 patch.";
    rowTag = (r) => `patch ${r}`;
  } else {
    // x.transpose(0, 1): out[c, r] = x[r, c]
    outputRows = Array.from({ length: 4 }, (_, c) =>
      Array.from({ length: 4 }, (_, r) => SOURCE_IMAGE[r]?.[c] ?? 0),
    );
    label = "Transpose (0, 1)";
    expression = "x.transpose(0, 1)";
    note = "Swapping rows and columns reads down each column with stride 4 in flat memory.";
    rowTag = (c) => `col ${c}`;
  }

  const traversalOrder = outputRows.flat();
  const rowPatches = outputRows.map((row) => row.map(geometricPatchOf));
  const preservesFlatOrder = traversalOrder.every((val, idx) => val === idx);
  const allRowsPurePatches = rowPatches.every((patches) => {
    const first = patches[0];
    return patches.length === 4 && patches.every((p) => p === first);
  });
  const rowsContiguousInMemory = outputRows.every(isContiguousRun);

  return {
    id: mode,
    label,
    expression,
    outputRows,
    traversalOrder,
    rowPatches,
    preservesFlatOrder,
    allRowsPurePatches,
    rowsContiguousInMemory,
    rowTag,
    note,
  };
}
