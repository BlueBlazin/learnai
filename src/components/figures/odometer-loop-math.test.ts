import { describe, expect, it } from "vitest";
import {
  ODOMETER_PRESETS,
  ODOMETER_STORAGE_LENGTH,
  stepIndexForCoord,
  traceOdometer,
} from "./odometer-loop-math";

describe("traceOdometer", () => {
  it("matches the dyad-strided-loop example for offset 1, shape (2, 3), strides (2, 4)", () => {
    const trace = traceOdometer("sliced");
    expect(trace.positions).toEqual([1, 5, 9, 3, 7, 11]);
    expect(trace.steps[0]?.transition.kind).toBe("start");
    expect(trace.steps[1]?.transition.kind).toBe("advance");
    expect(trace.steps[2]?.transition.kind).toBe("advance");
    expect(trace.steps[3]?.transition).toMatchObject({
      kind: "carry",
      prevPos: 9,
      overflowPos: 13,
      afterResetPos: 1,
      resetSpan: 12,
      carryStride: 2,
    });
    expect(trace.steps[5]?.isLast).toBe(true);
  });

  it("repeats cells cleanly when axis 0 has broadcast stride 0", () => {
    const trace = traceOdometer("broadcast");
    expect(trace.positions).toEqual([4, 5, 6, 4, 5, 6]);
    expect(trace.steps[3]?.coords).toEqual([1, 0]);
    expect(trace.steps[3]?.transition.kind).toBe("carry");
  });

  it("matches the address formula at every single step of every preset", () => {
    for (const preset of ODOMETER_PRESETS) {
      const trace = traceOdometer(preset.id);
      expect(trace.steps).toHaveLength(preset.shape[0] * preset.shape[1]);
      for (const step of trace.steps) {
        const [i, j] = step.coords;
        const expected = preset.offset + i * preset.strides[0] + j * preset.strides[1];
        expect(step.pos).toBe(expected);
        expect(step.pos).toBeGreaterThanOrEqual(0);
        expect(step.pos).toBeLessThan(ODOMETER_STORAGE_LENGTH);
        expect(stepIndexForCoord(preset.shape, i, j)).toBe(step.stepIndex);
      }
    }
  });
});
