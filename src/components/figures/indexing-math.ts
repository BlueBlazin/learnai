/**
 * Contrasting cases for multi-axis advanced indexing behind the `indexing-modes`
 * interactive figure, matching `problems/tensors/paired-and-outer-indexing`.
 */

export type IndexingModeId = "paired" | "outer" | "slice" | "per_row";

/** Fixed 3x4 matrix where `x[i, j] = 10 * i + j` so every value encodes its coordinates. */
export const SOURCE_MATRIX: readonly (readonly number[])[] = [
  [0, 1, 2, 3],
  [10, 11, 12, 13],
  [20, 21, 22, 23],
];

export const PAIRED_ROWS = [2, 0] as const;
export const PAIRED_COLS = [3, 1] as const;
export const PER_ROW_IDX: readonly (readonly number[])[] = [
  [3, 1],
  [0, 2],
  [2, 2],
];

export interface IndexedCell {
  /** Position in the output grid (for 1D outputs `outRow` is always 0). */
  outRow: number;
  outCol: number;
  /** Source row and column read from `x`. */
  srcRow: number;
  srcCol: number;
  /** Value read: `x[srcRow][srcCol]`. */
  value: number;
}

export interface IndexingModeSpec {
  id: IndexingModeId;
  label: string;
  expression: string;
  iShape: string;
  jShape: string;
  outShape: readonly number[];
  outRank: 1 | 2;
  /** Rows of broadcast `(srcRow, srcCol)` reads; 1D modes have a single row. */
  grid: IndexedCell[][];
}

/** Format an integer entry of `x` as two digits (`00`..`23`) so row and column are immediately legible. */
export function formatCoordValue(value: number): string {
  return String(value).padStart(2, "0");
}

function readSource(row: number, col: number): number {
  return SOURCE_MATRIX[row]?.[col] ?? 0;
}

/** Build the broadcast index pairs and output values for one indexing mode. */
export function computeIndexing(mode: IndexingModeId): IndexingModeSpec {
  if (mode === "paired") {
    const row: IndexedCell[] = PAIRED_ROWS.map((srcRow, k) => {
      const srcCol = PAIRED_COLS[k] ?? 0;
      return { outRow: 0, outCol: k, srcRow, srcCol, value: readSource(srcRow, srcCol) };
    });
    return {
      id: "paired",
      label: "Paired",
      expression: "x[rows, cols]",
      iShape: "(2,)",
      jShape: "(2,)",
      outShape: [2],
      outRank: 1,
      grid: [row],
    };
  }

  if (mode === "outer") {
    const grid: IndexedCell[][] = PAIRED_ROWS.map((srcRow, outRow) =>
      PAIRED_COLS.map((srcCol, outCol) => ({
        outRow,
        outCol,
        srcRow,
        srcCol,
        value: readSource(srcRow, srcCol),
      })),
    );
    return {
      id: "outer",
      label: "Outer / Block",
      expression: "x[rows[:, None], cols[None, :]]",
      iShape: "(2, 1)",
      jShape: "(1, 2)",
      outShape: [2, 2],
      outRank: 2,
      grid,
    };
  }

  if (mode === "slice") {
    const grid: IndexedCell[][] = [0, 1, 2].map((srcRow, outRow) =>
      PAIRED_COLS.map((srcCol, outCol) => ({
        outRow,
        outCol,
        srcRow,
        srcCol,
        value: readSource(srcRow, srcCol),
      })),
    );
    return {
      id: "slice",
      label: "Slice + index",
      expression: "x[:, cols]",
      iShape: ": (3)",
      jShape: "(2,)",
      outShape: [3, 2],
      outRank: 2,
      grid,
    };
  }

  const grid: IndexedCell[][] = PER_ROW_IDX.map((rowCols, outRow) =>
    rowCols.map((srcCol, outCol) => ({
      outRow,
      outCol,
      srcRow: outRow,
      srcCol,
      value: readSource(outRow, srcCol),
    })),
  );
  return {
    id: "per_row",
    label: "Per-row",
    expression: "x[arange(3)[:, None], idx]",
    iShape: "(3, 1)",
    jShape: "(3, 2)",
    outShape: [3, 2],
    outRank: 2,
    grid,
  };
}

/** Count how many output cells read each `(row, col)` entry of `x`. */
export function sourceReadCounts(spec: IndexingModeSpec): number[][] {
  const counts = SOURCE_MATRIX.map((row) => row.map(() => 0));
  for (const row of spec.grid) {
    for (const cell of row) {
      const target = counts[cell.srcRow];
      if (target && cell.srcCol >= 0 && cell.srcCol < target.length) {
        target[cell.srcCol] = (target[cell.srcCol] ?? 0) + 1;
      }
    }
  }
  return counts;
}

/** Format the readout formula for one output cell: `out[0] = x[2, 3]` or `out[1, 0] = x[0, 3]`. */
export function formatIndexFormula(spec: IndexingModeSpec, cell: IndexedCell): string {
  const lhs = spec.outRank === 1 ? `out[${cell.outCol}]` : `out[${cell.outRow}, ${cell.outCol}]`;
  return `${lhs} = x[${cell.srcRow}, ${cell.srcCol}] = ${formatCoordValue(cell.value)}`;
}
