/**
 * Right-aligned broadcasting math behind the `broadcast-align` interactive figure,
 * matching the examples and warnings in `problems/tensors/broadcast-align`.
 */

export type BroadcastPresetId = "scale_rows" | "pairwise" | "silent_trap";

export type AxisStatus = "match" | "stretch_a" | "stretch_b" | "mismatch";

export type BroadcastOutcome = "ok" | "silent_trap" | "error";

export interface AlignedAxis {
  /** Zero-based position in the right-aligned broadcast grid (left to right). */
  index: number;
  aSize: number;
  aImplicit: boolean;
  aLabel: string;
  bSize: number;
  bImplicit: boolean;
  bLabel: string;
  /** Resulting size along this axis, or null when `aSize` and `bSize` conflict. */
  outSize: number | null;
  status: AxisStatus;
  /** True when sizes numerically match (`aSize === bSize`) but their semantic meanings disagree. */
  semanticMismatch: boolean;
}

export interface ShapeAlignmentResult {
  axes: AlignedAxis[];
  outShape: number[] | null;
  valid: boolean;
}

export interface AlignmentOption {
  id: string;
  label: string;
  aExpr: string;
  aShape: readonly number[];
  aLabels: readonly string[];
  bExpr: string;
  bShape: readonly number[];
  bLabels: readonly string[];
}

export interface BroadcastPreset {
  id: BroadcastPresetId;
  label: string;
  description: string;
  defaultOptionId: string;
  options: readonly AlignmentOption[];
}

export interface BroadcastEvaluation {
  preset: BroadcastPreset;
  option: AlignmentOption;
  axes: AlignedAxis[];
  outShape: number[] | null;
  outcome: BroadcastOutcome;
  statusText: string;
  detailText: string;
}

/** Format a tensor shape tuple the way Python prints it: `()`, `(3,)`, `(3, 2, 4)`. */
export function formatShape(shape: readonly number[]): string {
  if (shape.length === 0) return "()";
  if (shape.length === 1) return `(${shape[0]},)`;
  return `(${shape.join(", ")})`;
}

/**
 * Right-align two shapes, left-padding the shorter shape with implicit 1s,
 * and determine whether each column matches, stretches, or conflicts.
 */
export function alignShapes(
  aShape: readonly number[],
  bShape: readonly number[],
  aLabels: readonly string[] = [],
  bLabels: readonly string[] = [],
): ShapeAlignmentResult {
  const rank = Math.max(aShape.length, bShape.length);
  const aPad = rank - aShape.length;
  const bPad = rank - bShape.length;

  const axes: AlignedAxis[] = [];
  for (let index = 0; index < rank; index += 1) {
    const aImplicit = index < aPad;
    const bImplicit = index < bPad;
    const aSize = aImplicit ? 1 : (aShape[index - aPad] ?? 1);
    const bSize = bImplicit ? 1 : (bShape[index - bPad] ?? 1);
    const aLabel = aImplicit ? "1" : (aLabels[index - aPad] ?? String(aSize));
    const bLabel = bImplicit ? "1" : (bLabels[index - bPad] ?? String(bSize));

    let status: AxisStatus;
    let outSize: number | null;
    if (aSize === bSize) {
      status = "match";
      outSize = aSize;
    } else if (aSize === 1) {
      status = "stretch_a";
      outSize = bSize;
    } else if (bSize === 1) {
      status = "stretch_b";
      outSize = aSize;
    } else {
      status = "mismatch";
      outSize = null;
    }

    const semanticMismatch =
      status === "match" && !aImplicit && !bImplicit && aLabel !== "1" && bLabel !== "1" && aLabel !== bLabel;

    axes.push({
      index,
      aSize,
      aImplicit,
      aLabel,
      bSize,
      bImplicit,
      bLabel,
      outSize,
      status,
      semanticMismatch,
    });
  }

  const valid = axes.every((axis) => axis.status !== "mismatch");
  const outShape = valid ? axes.map((axis) => axis.outSize ?? 1) : null;
  return { axes, outShape, valid };
}

export const BROADCAST_PRESETS: readonly BroadcastPreset[] = [
  {
    id: "scale_rows",
    label: "scale_rows",
    description: "Scale each batch item in x (B, T, D) by s (B,).",
    defaultOptionId: "two_none",
    options: [
      {
        id: "raw",
        label: "s",
        aExpr: "x",
        aShape: [3, 2, 4],
        aLabels: ["B", "T", "D"],
        bExpr: "s",
        bShape: [3],
        bLabels: ["B"],
      },
      {
        id: "one_none",
        label: "s[:, None]",
        aExpr: "x",
        aShape: [3, 2, 4],
        aLabels: ["B", "T", "D"],
        bExpr: "s[:, None]",
        bShape: [3, 1],
        bLabels: ["B", "1"],
      },
      {
        id: "two_none",
        label: "s[:, None, None]",
        aExpr: "x",
        aShape: [3, 2, 4],
        aLabels: ["B", "T", "D"],
        bExpr: "s[:, None, None]",
        bShape: [3, 1, 1],
        bLabels: ["B", "1", "1"],
      },
    ],
  },
  {
    id: "pairwise",
    label: "pairwise",
    description: "Subtract every point in b (M, D) from every point in a (N, D).",
    defaultOptionId: "aligned",
    options: [
      {
        id: "raw",
        label: "raw a, b",
        aExpr: "a",
        aShape: [3, 2],
        aLabels: ["N", "D"],
        bExpr: "b",
        bShape: [4, 2],
        bLabels: ["M", "D"],
      },
      {
        id: "aligned",
        label: "a[:, None, :], b[None, :, :]",
        aExpr: "a[:, None, :]",
        aShape: [3, 1, 2],
        aLabels: ["N", "1", "D"],
        bExpr: "b[None, :, :]",
        bShape: [1, 4, 2],
        bLabels: ["1", "M", "D"],
      },
    ],
  },
  {
    id: "silent_trap",
    label: "silent trap (B = D)",
    description: "When B = D = 3, raw x * s aligns s with D instead of B without raising an error.",
    defaultOptionId: "raw",
    options: [
      {
        id: "raw",
        label: "s (trap)",
        aExpr: "x",
        aShape: [3, 2, 3],
        aLabels: ["B", "T", "D"],
        bExpr: "s",
        bShape: [3],
        bLabels: ["B"],
      },
      {
        id: "one_none",
        label: "s[:, None]",
        aExpr: "x",
        aShape: [3, 2, 3],
        aLabels: ["B", "T", "D"],
        bExpr: "s[:, None]",
        bShape: [3, 1],
        bLabels: ["B", "1"],
      },
      {
        id: "two_none",
        label: "s[:, None, None]",
        aExpr: "x",
        aShape: [3, 2, 3],
        aLabels: ["B", "T", "D"],
        bExpr: "s[:, None, None]",
        bShape: [3, 1, 1],
        bLabels: ["B", "1", "1"],
      },
    ],
  },
] as const;

export function getPreset(presetId: BroadcastPresetId): BroadcastPreset {
  const found = BROADCAST_PRESETS.find((preset) => preset.id === presetId);
  return found ?? (BROADCAST_PRESETS[0] as BroadcastPreset);
}

/** Evaluate a preset + alignment choice into right-aligned columns and a pedagogical diagnosis. */
export function evaluateBroadcast(presetId: BroadcastPresetId, optionId: string): BroadcastEvaluation {
  const preset = getPreset(presetId);
  const option =
    preset.options.find((item) => item.id === optionId) ??
    preset.options.find((item) => item.id === preset.defaultOptionId) ??
    (preset.options[0] as AlignmentOption);

  const { axes, outShape, valid } = alignShapes(option.aShape, option.bShape, option.aLabels, option.bLabels);

  if (!valid) {
    const conflict = axes.find((axis) => axis.status === "mismatch");
    return {
      preset,
      option,
      axes,
      outShape: null,
      outcome: "error",
      statusText: "Broadcast error",
      detailText: conflict
        ? `Axis ${conflict.index} collides: ${conflict.aSize} (${conflict.aLabel}) vs ${conflict.bSize} (${conflict.bLabel}).`
        : "Incompatible axis sizes.",
    };
  }

  const trap = axes.find((axis) => axis.semanticMismatch);
  if (trap) {
    return {
      preset,
      option,
      axes,
      outShape,
      outcome: "silent_trap",
      statusText: `Silent bug: aligns ${option.bExpr} with ${trap.aLabel}`,
      detailText: `${trap.bLabel} and ${trap.aLabel} both equal ${trap.aSize}, so broadcasting runs without error on the wrong axis.`,
    };
  }

  if (preset.id === "pairwise") {
    return {
      preset,
      option,
      axes,
      outShape,
      outcome: "ok",
      statusText: "Crosses N × M, keeps D",
      detailText: "Axis 0 stretches 1 → 3 (N), axis 1 stretches 1 → 4 (M), and feature axis D = 2 aligns.",
    };
  }

  return {
    preset,
    option,
    axes,
    outShape,
    outcome: "ok",
    statusText: "Aligns s with B",
    detailText: "Two trailing None axes shift B to axis 0; T and D stretch from 1.",
  };
}
