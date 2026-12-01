/**
 * Pure address-formula math behind the `strided-address` interactive figure,
 * matching `problems/dyad/dyad-storage-and-strides`.
 */

export type StridedPresetId = "contiguous" | "transposed" | "sliced" | "broadcast" | "column_strided";

export const STORAGE_LENGTH = 12;

/** Flat 1-D storage holding `0..11`, where each cell holds its own position. */
export const STORAGE_CELLS: readonly number[] = Array.from({ length: STORAGE_LENGTH }, (_, i) => i);

export interface StridedPreset {
  id: StridedPresetId;
  label: string;
  expression: string;
  offset: number;
  shape: readonly [number, number];
  strides: readonly [number, number];
  defaultCoord: readonly [number, number];
  note: string;
}

export const STRIDED_PRESETS: readonly [StridedPreset, ...StridedPreset[]] = [
  {
    id: "contiguous",
    label: "Contiguous",
    expression: "Tensor(s, (2, 3), (3, 1), 0)",
    offset: 0,
    shape: [2, 3],
    strides: [3, 1],
    defaultCoord: [1, 2],
    note: "Row-major contiguous layout: each column step moves 1 cell, each row step skips 3 cells.",
  },
  {
    id: "transposed",
    label: "Transposed",
    expression: "Tensor(s, (3, 2), (1, 3), 0)",
    offset: 0,
    shape: [3, 2],
    strides: [1, 3],
    defaultCoord: [1, 1],
    note: "Swapping shape and strides walks the same six cells column-first without moving any data.",
  },
  {
    id: "sliced",
    label: "Offset + gap",
    expression: "Tensor(s, (2, 3), (6, 2), 1)",
    offset: 1,
    shape: [2, 3],
    strides: [6, 2],
    defaultCoord: [1, 2],
    note: "Offset 1 shifts the origin; strides (6, 2) skip every other cell in a row and jump 6 per row.",
  },
  {
    id: "broadcast",
    label: "Broadcast (s0=0)",
    expression: "Tensor(s, (3, 3), (0, 1), 2)",
    offset: 2,
    shape: [3, 3],
    strides: [0, 1],
    defaultCoord: [2, 1],
    note: "Stride 0 on axis 0 means every row index i contributes 0, so all three rows alias cells 2, 3, 4.",
  },
  {
    id: "column_strided",
    label: "Column-strided",
    expression: "Tensor(s, (2, 3), (2, 4), 1)",
    offset: 1,
    shape: [2, 3],
    strides: [2, 4],
    defaultCoord: [1, 1],
    note: "Column stride 4 exceeds row stride 2: moving right across a row jumps farther in storage than moving down.",
  },
];

export function getStridedPreset(id: StridedPresetId): StridedPreset {
  return STRIDED_PRESETS.find((preset) => preset.id === id) ?? STRIDED_PRESETS[0];
}

/** Evaluate `offset + i * strides[0] + j * strides[1]`. */
export function addressOf(offset: number, strides: readonly [number, number], i: number, j: number): number {
  return offset + i * strides[0] + j * strides[1];
}

export interface StridedCell {
  i: number;
  j: number;
  address: number;
}

export interface AddressTerms {
  offset: number;
  i: number;
  j: number;
  s0: number;
  s1: number;
  rowTerm: number;
  colTerm: number;
  afterRow: number;
  address: number;
  formula: string;
}

export interface StridedViewState {
  preset: StridedPreset;
  i: number;
  j: number;
  grid: StridedCell[][];
  coveredCounts: number[];
  terms: AddressTerms;
  isContiguous: boolean;
  hasAliasing: boolean;
  layoutTag: string;
}

/**
 * Compute the 2-D strided view grid, per-storage-cell coverage counts,
 * and term-by-term address breakdown for `(i, j)`.
 */
export function computeStridedView(presetId: StridedPresetId, rawI: number, rawJ: number): StridedViewState {
  const preset = getStridedPreset(presetId);
  const [rows, cols] = preset.shape;
  const [s0, s1] = preset.strides;
  const i = Math.max(0, Math.min(rows - 1, Math.trunc(rawI)));
  const j = Math.max(0, Math.min(cols - 1, Math.trunc(rawJ)));

  const coveredCounts = Array.from({ length: STORAGE_LENGTH }, () => 0);
  const grid: StridedCell[][] = [];
  for (let r = 0; r < rows; r += 1) {
    const row: StridedCell[] = [];
    for (let c = 0; c < cols; c += 1) {
      const address = addressOf(preset.offset, preset.strides, r, c);
      row.push({ i: r, j: c, address });
      if (address >= 0 && address < STORAGE_LENGTH) {
        coveredCounts[address] = (coveredCounts[address] ?? 0) + 1;
      }
    }
    grid.push(row);
  }

  const rowTerm = i * s0;
  const colTerm = j * s1;
  const afterRow = preset.offset + rowTerm;
  const address = afterRow + colTerm;
  const formula = `${preset.offset} + ${i}·${s0} + ${j}·${s1} = ${address}`;

  const isContiguous = (cols <= 1 || s1 === 1) && (rows <= 1 || s0 === cols);
  const hasAliasing = coveredCounts.some((count) => count > 1);
  const layoutTag = isContiguous
    ? "contiguous"
    : hasAliasing
      ? "broadcast (aliased)"
      : "strided (non-contiguous)";

  return {
    preset,
    i,
    j,
    grid,
    coveredCounts,
    terms: {
      offset: preset.offset,
      i,
      j,
      s0,
      s1,
      rowTerm,
      colTerm,
      afterRow,
      address,
      formula,
    },
    isContiguous,
    hasAliasing,
    layoutTag,
  };
}
