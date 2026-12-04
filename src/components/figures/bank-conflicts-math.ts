/**
 * Shared-memory 32-bank conflict and CUTLASS XOR swizzle math behind the
 * `bank-conflicts` interactive figure, matching
 * `problems/gpu-execution/gpu-bank-swizzle`.
 */

export type TileLayout = "naive" | "padded" | "swizzle";
export type AccessMode = "row" | "col";

export const TILE_DIM = 32;
export const NUM_BANKS = 32;
export const WORD_BYTES = 4;
export const PREVIEW_DIM = 8;
/**
 * Row 1 (for row reads) and Column 1 (for column reads) distinguish all three
 * layouts visually: naive keeps bank c, +1 padded shifts by +1 mod 32, and
 * Swizzle<5,0,5> XOR-swaps adjacent bank pairs.
 */
export const TARGET_INDEX = 1;

export interface LaneAccess {
  readonly lane: number;
  readonly row: number;
  readonly col: number;
  readonly physWord: number;
  readonly bank: number;
}

export interface TileCell {
  readonly row: number;
  readonly col: number;
  readonly physWord: number;
  readonly bank: number;
  readonly active: boolean;
}

export interface BankAccessAnalysis {
  readonly layout: TileLayout;
  readonly access: AccessMode;
  readonly targetIndex: number;
  readonly rowStrideWords: number;
  readonly paddingWords: number;
  readonly row1ByteOffset: number;
  readonly row1Aligned16: boolean;
  readonly alignmentLabel: string;
  readonly formula: string;
  readonly lanes: readonly LaneAccess[];
  /** Distinct physical words hit per shared-memory bank `0..31`. */
  readonly bankHits: readonly number[];
  /** Worst-case conflict ways across all 32 banks (1 = conflict-free). */
  readonly ways: number;
  /** Bank index that received the maximum number of hits. */
  readonly hottestBank: number;
  /** Top-left `8x8` corner of the `32x32` tile. */
  readonly previewGrid: readonly (readonly TileCell[])[];
}

/**
 * CUTLASS/CuTe `Swizzle<B, M, S>` bit map on a non-negative integer offset.
 * Requires `sShift >= bBits` so source and destination bitfields are disjoint.
 */
export function swizzleOffset(offset: number, bBits: number, mBase: number, sShift: number): number {
  if (offset < 0 || bBits < 0 || mBase < 0 || sShift < bBits) {
    throw new RangeError(`Invalid swizzle parameters: offset=${offset}, B=${bBits}, M=${mBase}, S=${sShift}`);
  }
  if (bBits === 0) return offset;
  const mask = ((1 << bBits) - 1) << (mBase + sShift);
  return offset ^ ((offset & mask) >>> sShift);
}

/** Map logical `(row, col)` in a `32x32` float32 tile to its physical 4-byte word index. */
export function physicalWord(row: number, col: number, layout: TileLayout): number {
  if (layout === "padded") {
    return row * (TILE_DIM + 1) + col;
  }
  const linear = row * TILE_DIM + col;
  if (layout === "swizzle") {
    return swizzleOffset(linear, 5, 0, 5);
  }
  return linear;
}

/** Shared-memory bank index `0..31` for a 4-byte word index. */
export function bankOfWord(physWord: number): number {
  return ((physWord % NUM_BANKS) + NUM_BANKS) % NUM_BANKS;
}

/** Analyze one 32-lane warp reading row `targetIndex` or column `targetIndex`. */
export function analyzeBankAccess(
  layout: TileLayout,
  access: AccessMode,
  targetIndex: number = TARGET_INDEX,
): BankAccessAnalysis {
  const rowStrideWords = layout === "padded" ? TILE_DIM + 1 : TILE_DIM;
  const paddingWords = layout === "padded" ? TILE_DIM : 0;
  const row1ByteOffset = rowStrideWords * WORD_BYTES;
  const row1Aligned16 = row1ByteOffset % 16 === 0;

  let alignmentLabel: string;
  let formula: string;
  if (layout === "naive") {
    alignmentLabel = "16 B aligned (128 B rows)";
    formula = "phys = 32*r + c";
  } else if (layout === "padded") {
    alignmentLabel = "Broken on odd rows (132 B)";
    formula = "phys = 33*r + c";
  } else {
    alignmentLabel = "128 B rows (M=0; M=2 vec4)";
    formula = "phys = 32*r + (c ^ r)";
  }

  const lanes: LaneAccess[] = [];
  const wordsByBank: Set<number>[] = Array.from({ length: NUM_BANKS }, () => new Set<number>());

  for (let lane = 0; lane < TILE_DIM; lane += 1) {
    const row = access === "row" ? targetIndex : lane;
    const col = access === "row" ? lane : targetIndex;
    const physWord = physicalWord(row, col, layout);
    const bank = bankOfWord(physWord);
    lanes.push({ lane, row, col, physWord, bank });
    wordsByBank[bank]?.add(physWord);
  }

  const bankHits = wordsByBank.map((set) => set.size);
  let ways = 0;
  let hottestBank = 0;
  for (let b = 0; b < NUM_BANKS; b += 1) {
    const hits = bankHits[b] ?? 0;
    if (hits > ways) {
      ways = hits;
      hottestBank = b;
    }
  }

  const previewGrid: TileCell[][] = [];
  for (let row = 0; row < PREVIEW_DIM; row += 1) {
    const rowCells: TileCell[] = [];
    for (let col = 0; col < PREVIEW_DIM; col += 1) {
      const physWord = physicalWord(row, col, layout);
      const bank = bankOfWord(physWord);
      const active = access === "row" ? row === targetIndex : col === targetIndex;
      rowCells.push({ row, col, physWord, bank, active });
    }
    previewGrid.push(rowCells);
  }

  return {
    layout,
    access,
    targetIndex,
    rowStrideWords,
    paddingWords,
    row1ByteOffset,
    row1Aligned16,
    alignmentLabel,
    formula,
    lanes,
    bankHits,
    ways,
    hottestBank,
    previewGrid,
  };
}
