/**
 * Static workspace arena packing math behind the `arena-planner` interactive
 * figure, matching OpenXLA's decreasing-size best-fit allocator
 * (`GlobalDecreasingSizeBestFitHeap`) in
 * `problems/fusion-and-memory/forge-memory-planner`.
 */

export type ArenaPolicy = "best-fit" | "naive";
export type ArenaAlign = 64 | 256;

export type BufferRole = "norm" | "linear" | "attn" | "cache" | "mlp" | "softmax";

export interface BufferInterval {
  readonly name: string;
  readonly birth: number;
  readonly death: number;
  readonly nbytes: number;
  readonly role: BufferRole;
}

export interface PlacedBuffer {
  readonly name: string;
  readonly birth: number;
  readonly death: number;
  readonly nbytes: number;
  readonly slotSize: number;
  readonly paddingBytes: number;
  readonly offset: number;
  readonly endOffset: number;
  readonly role: BufferRole;
  /** Order in which the allocator placed this buffer (1-based). */
  readonly placeOrder: number;
}

export interface ArenaPlanResult {
  readonly policy: ArenaPolicy;
  readonly align: ArenaAlign;
  readonly totalBytes: number;
  readonly naiveBytes: number;
  readonly rawBytes: number;
  readonly totalPaddingBytes: number;
  readonly savedBytes: number;
  readonly savedPercent: number;
  readonly peakStep: number;
  readonly peakLiveAlignedBytes: number;
  readonly placements: readonly PlacedBuffer[];
  readonly maxStep: number;
}

/**
 * Six activation buffers over execution steps `t = 0..5` from a single
 * Transformer block (norm -> QKV -> attention scores -> output -> MLP -> out).
 */
export const ARENA_BUFFERS: readonly BufferInterval[] = [
  { name: "x_norm", birth: 0, death: 2, nbytes: 300, role: "norm" },
  { name: "qkv", birth: 0, death: 1, nbytes: 1024, role: "linear" },
  { name: "scores", birth: 1, death: 2, nbytes: 400, role: "attn" },
  { name: "attn_out", birth: 2, death: 4, nbytes: 360, role: "cache" },
  { name: "mlp_up", birth: 3, death: 4, nbytes: 1120, role: "mlp" },
  { name: "out", birth: 4, death: 5, nbytes: 680, role: "softmax" },
];

export const ARENA_NUM_STEPS = 6;

/** Round `nbytes` up to the nearest multiple of `align`. */
export function alignUp(nbytes: number, align: number): number {
  if (nbytes < 0 || align <= 0) {
    throw new RangeError(`Invalid alignUp arguments: nbytes=${nbytes}, align=${align}`);
  }
  if (nbytes === 0) return 0;
  return Math.ceil(nbytes / align) * align;
}

/** Closed-interval liveness interference: `[a.birth, a.death]` meets `[b.birth, b.death]`. */
export function intervalsOverlap(
  a: Pick<BufferInterval, "birth" | "death">,
  b: Pick<BufferInterval, "birth" | "death">,
): boolean {
  return a.birth <= b.death && b.birth <= a.death;
}

/** Compute the aligned slot size for a buffer (`max(nbytes, 4)` rounded up). */
export function slotSizeOf(nbytes: number, align: number): number {
  return alignUp(Math.max(nbytes, 4), align);
}

/**
 * Pack buffers into a single static byte arena using either decreasing-size
 * best-fit interval reuse (`best-fit`) or sequential bump allocation without
 * reuse (`naive`).
 */
export function planArena(
  buffers: readonly BufferInterval[],
  policy: ArenaPolicy,
  align: ArenaAlign,
): ArenaPlanResult {
  const maxStep = buffers.reduce((acc, b) => Math.max(acc, b.death), 0);
  const rawBytes = buffers.reduce((sum, b) => sum + b.nbytes, 0);
  const slotByName = new Map(buffers.map((b) => [b.name, slotSizeOf(b.nbytes, align)]));
  const naiveBytes = buffers.reduce((sum, b) => sum + (slotByName.get(b.name) ?? 0), 0);
  const totalPaddingBytes = naiveBytes - rawBytes;

  let peakStep = 0;
  let peakLiveAlignedBytes = 0;
  for (let t = 0; t <= maxStep; t += 1) {
    const liveAtT = buffers
      .filter((b) => b.birth <= t && t <= b.death)
      .reduce((sum, b) => sum + (slotByName.get(b.name) ?? 0), 0);
    if (liveAtT > peakLiveAlignedBytes) {
      peakLiveAlignedBytes = liveAtT;
      peakStep = t;
    }
  }

  const placed: PlacedBuffer[] = [];

  if (policy === "naive") {
    const ordered = [...buffers].sort((a, b) => a.birth - b.birth || a.name.localeCompare(b.name));
    let cursor = 0;
    ordered.forEach((iv, idx) => {
      const slotSize = slotByName.get(iv.name) ?? 0;
      placed.push({
        name: iv.name,
        birth: iv.birth,
        death: iv.death,
        nbytes: iv.nbytes,
        slotSize,
        paddingBytes: slotSize - iv.nbytes,
        offset: cursor,
        endOffset: cursor + slotSize,
        role: iv.role,
        placeOrder: idx + 1,
      });
      cursor += slotSize;
    });
  } else {
    const ordered = [...buffers].sort((a, b) => {
      const sizeDiff = (slotByName.get(b.name) ?? 0) - (slotByName.get(a.name) ?? 0);
      if (sizeDiff !== 0) return sizeDiff;
      const lifeDiff = b.death - b.birth - (a.death - a.birth);
      if (lifeDiff !== 0) return lifeDiff;
      if (a.birth !== b.birth) return a.birth - b.birth;
      return a.name.localeCompare(b.name);
    });

    ordered.forEach((iv, idx) => {
      const slotSize = slotByName.get(iv.name) ?? 0;
      const busy = placed
        .filter((other) => intervalsOverlap(iv, other))
        .map((other) => [other.offset, other.endOffset] as const)
        .sort((a, b) => a[0] - b[0]);

      const merged: [number, number][] = [];
      for (const [start, end] of busy) {
        const last = merged[merged.length - 1];
        if (!last || start > last[1]) {
          merged.push([start, end]);
        } else if (end > last[1]) {
          last[1] = end;
        }
      }

      let bestOffset: number | null = null;
      let bestGap = Number.POSITIVE_INFINITY;
      let cursor = 0;
      for (const [start, end] of merged) {
        const gap = start - cursor;
        if (gap >= slotSize && gap < bestGap) {
          bestGap = gap;
          bestOffset = cursor;
        }
        cursor = end;
      }
      const chosenOffset = bestOffset !== null ? bestOffset : cursor;

      placed.push({
        name: iv.name,
        birth: iv.birth,
        death: iv.death,
        nbytes: iv.nbytes,
        slotSize,
        paddingBytes: slotSize - iv.nbytes,
        offset: chosenOffset,
        endOffset: chosenOffset + slotSize,
        role: iv.role,
        placeOrder: idx + 1,
      });
    });
  }

  const totalBytes = placed.reduce((acc, p) => Math.max(acc, p.endOffset), 0);
  const savedBytes = Math.max(0, naiveBytes - totalBytes);
  const savedPercent = naiveBytes > 0 ? (savedBytes / naiveBytes) * 100 : 0;

  return {
    policy,
    align,
    totalBytes,
    naiveBytes,
    rawBytes,
    totalPaddingBytes,
    savedBytes,
    savedPercent,
    peakStep,
    peakLiveAlignedBytes,
    placements: placed,
    maxStep,
  };
}

/** Verify alignment, bounds, coverage, and zero byte-range overlap on interfering intervals. */
export function verifyArenaPlan(buffers: readonly BufferInterval[], plan: ArenaPlanResult): boolean {
  const byName = new Map(plan.placements.map((p) => [p.name, p]));
  for (const iv of buffers) {
    const p = byName.get(iv.name);
    if (!p) return false;
    const expectedSlot = slotSizeOf(iv.nbytes, plan.align);
    if (p.slotSize !== expectedSlot) return false;
    if (p.offset < 0 || p.offset % plan.align !== 0) return false;
    if (p.endOffset !== p.offset + expectedSlot || p.endOffset > plan.totalBytes) return false;
  }

  for (let i = 0; i < plan.placements.length; i += 1) {
    const a = plan.placements[i];
    if (!a) continue;
    for (let j = i + 1; j < plan.placements.length; j += 1) {
      const b = plan.placements[j];
      if (!b) continue;
      if (intervalsOverlap(a, b) && a.offset < b.endOffset && b.offset < a.endOffset) {
        return false;
      }
    }
  }
  return true;
}

/** Fixed Y-axis upper bound (naive 256-byte total) so mode switches keep one shared scale. */
export const ARENA_CHART_MAX_BYTES = planArena(ARENA_BUFFERS, "naive", 256).totalBytes;
