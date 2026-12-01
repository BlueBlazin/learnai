/**
 * Coordinate odometer loop math behind the `odometer-loop` interactive figure,
 * matching `problems/dyad/dyad-strided-loop`.
 */

export type OdometerPresetId = "sliced" | "contiguous" | "transposed" | "broadcast";

export const ODOMETER_STORAGE_LENGTH = 12;

export const ODOMETER_STORAGE_CELLS: readonly number[] = Array.from(
  { length: ODOMETER_STORAGE_LENGTH },
  (_, i) => i,
);

export interface OdometerPreset {
  id: OdometerPresetId;
  label: string;
  expression: string;
  offset: number;
  shape: readonly [number, number];
  strides: readonly [number, number];
}

export const ODOMETER_PRESETS: readonly [OdometerPreset, ...OdometerPreset[]] = [
  {
    id: "sliced",
    label: "Sliced + transposed",
    expression: "View(buf, offset=1, shape=(2, 3), strides=(2, 4))",
    offset: 1,
    shape: [2, 3],
    strides: [2, 4],
  },
  {
    id: "contiguous",
    label: "Contiguous",
    expression: "View(buf, offset=0, shape=(2, 3), strides=(3, 1))",
    offset: 0,
    shape: [2, 3],
    strides: [3, 1],
  },
  {
    id: "transposed",
    label: "Transposed",
    expression: "View(buf, offset=0, shape=(3, 2), strides=(1, 3))",
    offset: 0,
    shape: [3, 2],
    strides: [1, 3],
  },
  {
    id: "broadcast",
    label: "Broadcast (s0=0)",
    expression: "View(buf, offset=4, shape=(2, 3), strides=(0, 1))",
    offset: 4,
    shape: [2, 3],
    strides: [0, 1],
  },
];

export function getOdometerPreset(id: OdometerPresetId): OdometerPreset {
  return ODOMETER_PRESETS.find((preset) => preset.id === id) ?? ODOMETER_PRESETS[0];
}

export type OdometerTransition =
  | {
      kind: "start";
      math: string;
      note: string;
    }
  | {
      kind: "advance";
      axis: 1;
      prevPos: number;
      stride: number;
      math: string;
      note: string;
    }
  | {
      kind: "carry";
      prevPos: number;
      overflowPos: number;
      afterResetPos: number;
      resetSpan: number;
      carryStride: number;
      math: string;
      note: string;
    };

export interface OdometerStep {
  stepIndex: number;
  coords: readonly [number, number];
  pos: number;
  prevPos: number | null;
  transition: OdometerTransition;
  isLast: boolean;
}

export interface OdometerTrace {
  preset: OdometerPreset;
  steps: readonly OdometerStep[];
  positions: readonly number[];
}

/**
 * Run the exact coordinate odometer walk on a 2-D view and record every step,
 * carry, reset, and running storage position.
 */
export function traceOdometer(presetId: OdometerPresetId): OdometerTrace {
  const preset = getOdometerPreset(presetId);
  const [n0, n1] = preset.shape;
  const [s0, s1] = preset.strides;
  const total = n0 * n1;
  const steps: OdometerStep[] = [];

  let i = 0;
  let j = 0;
  let pos = preset.offset;

  for (let stepIndex = 0; stepIndex < total; stepIndex += 1) {
    const isLast = stepIndex === total - 1;
    let transition: OdometerTransition;
    let prevPos: number | null = null;

    if (stepIndex === 0) {
      transition = {
        kind: "start",
        math: `pos = offset = ${preset.offset}`,
        note: `Start at coords (0, 0) and running position ${preset.offset} (the offset).`,
      };
    } else {
      const lastStep = steps[stepIndex - 1];
      prevPos = lastStep ? lastStep.pos : preset.offset;
      // Advance rightmost axis (axis 1) first.
      const nextJ = j + 1;
      const advancedPos = pos + s1;
      if (nextJ < n1) {
        j = nextJ;
        pos = advancedPos;
        transition = {
          kind: "advance",
          axis: 1,
          prevPos,
          stride: s1,
          math: `${prevPos} + ${s1} = ${pos}`,
          note: `Advance axis 1: coords → (${i}, ${j}), add stride ${s1} to reach cell ${pos}.`,
        };
      } else {
        // Axis 1 overflowed: reset axis 1 (- n1 * s1) and carry into axis 0 (+ s0).
        const resetSpan = n1 * s1;
        const afterResetPos = advancedPos - resetSpan;
        j = 0;
        i += 1;
        pos = afterResetPos + s0;
        transition = {
          kind: "carry",
          prevPos,
          overflowPos: advancedPos,
          afterResetPos,
          resetSpan,
          carryStride: s0,
          math: `${prevPos} + ${s1} − ${n1}·${s1} + ${s0} = ${pos}`,
          note:
            s0 === 0
              ? `Axis 1 hits ${n1}: reset (−${resetSpan} → ${afterResetPos}) and carry into axis 0 (+0), repeating cell ${pos}.`
              : `Axis 1 hits ${n1}: reset (−${resetSpan} → ${afterResetPos}) and carry into axis 0 (+${s0}) → cell ${pos}.`,
        };
      }
    }

    steps.push({
      stepIndex,
      coords: [i, j],
      pos,
      prevPos,
      transition,
      isLast,
    });
  }

  return {
    preset,
    steps,
    positions: steps.map((step) => step.pos),
  };
}

/** Find the step index for `(i, j)` in row-major order. */
export function stepIndexForCoord(shape: readonly [number, number], i: number, j: number): number {
  return i * shape[1] + j;
}
