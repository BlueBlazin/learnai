import { describe, expect, it } from "vitest";
import { computeRnnGradients, DIRECT_LOSS_GRAD, RNN_STEPS, TANH_DERIVS } from "./rnn-gradient-math";

describe("computeRnnGradients", () => {
  it("gives zero gradient from earlier losses k < t and unit direct gradient at k = t", () => {
    const res = computeRnnGradients("balanced", 2);
    expect(res.contributions[0]).toMatchObject({ k: 0, role: "past", magnitude: 0, hops: null });
    expect(res.contributions[1]).toMatchObject({ k: 1, role: "past", magnitude: 0, hops: null });
    expect(res.contributions[2]).toMatchObject({ k: 2, role: "direct", magnitude: 1, hops: 0 });
    expect(res.contributions[3]?.role).toBe("recurrent");
    expect(res.contributions[3]?.magnitude).toBeCloseTo(1.0 * (TANH_DERIVS[3] ?? 1), 6);
  });

  it("has zero recurrent gradient at the final step t = 3", () => {
    const res = computeRnnGradients("exploding", RNN_STEPS - 1);
    expect(res.directGrad).toBe(DIRECT_LOSS_GRAD);
    expect(res.recurrentGrad).toBe(0);
    expect(res.totalGrad).toBe(DIRECT_LOSS_GRAD);
    expect(res.farthestRatio).toBe(1);
  });

  it("decays monotonically in the vanishing regime (|w| = 0.5)", () => {
    const res = computeRnnGradients("vanishing", 0);
    const [m0 = 0, m1 = 0, m2 = 0, m3 = 0] = res.contributions.map((c) => c.magnitude);
    expect(m0).toBe(1);
    expect(m1).toBeLessThan(0.5);
    expect(m2).toBeLessThan(m1);
    expect(m3).toBeLessThan(m2);
    expect(m3).toBeCloseTo(
      0.5 * (TANH_DERIVS[1] ?? 1) * 0.5 * (TANH_DERIVS[2] ?? 1) * 0.5 * (TANH_DERIVS[3] ?? 1),
      6,
    );
    expect(res.totalGrad).toBeCloseTo(res.directGrad + res.recurrentGrad, 9);
  });

  it("grows monotonically in the exploding regime (|w| = 1.8)", () => {
    const res = computeRnnGradients("exploding", 0);
    const [m0 = 0, m1 = 0, m2 = 0, m3 = 0] = res.contributions.map((c) => c.magnitude);
    expect(m0).toBe(1);
    expect(m1).toBeGreaterThan(1.5);
    expect(m2).toBeGreaterThan(m1);
    expect(m3).toBeGreaterThan(4.5);
    expect(res.farthestRatio).toBeGreaterThan(4.5);
  });

  it("keeps balanced regime (|w| = 1.0) order-of-magnitude stable", () => {
    const res = computeRnnGradients("balanced", 0);
    expect(res.farthestRatio).toBeGreaterThan(0.75);
    expect(res.farthestRatio).toBeLessThanOrEqual(1);
  });
});
