import { describe, expect, it } from "vitest";
import { computeDependencies, popStepOf, simulateReadyQueueBackward } from "./ready-queue-math";

describe("computeDependencies", () => {
  it("counts incoming backward edges with Mul(h) having deps = 2", () => {
    expect(computeDependencies("y")).toEqual({
      y: 0,
      a: 1,
      b: 1,
      h: 2,
      x: 1,
    });
  });
});

describe("simulateReadyQueueBackward", () => {
  it("pops ready nodes in highest sequence_nr order and merges fan-out in InputBuffer", () => {
    const trace = simulateReadyQueueBackward();
    expect(trace).toHaveLength(6);

    // Pop sequence: y (seq 4), b (seq 3 > a's seq 2), a (seq 2), h (seq 1), x (seq 0)
    expect(trace.map((s) => s.poppedNode)).toEqual([null, "y", "b", "a", "h", "x"]);

    // After popping y, ReadyQueue has b ahead of a because seq(b)=3 > seq(a)=2.
    expect(trace[1]?.readyQueue).toEqual(["b", "a"]);

    // After popping b, Mul(h) has partial InputBuffer [14] and deps = 1 (still not_ready).
    expect(trace[2]?.nodes.h.deps).toBe(1);
    expect(trace[2]?.nodes.h.bufferSlot).toBe(14);
    expect(trace[2]?.nodes.h.contributions).toEqual([14]);
    expect(trace[2]?.readyQueue).toEqual(["a"]);

    // After popping a, Mul(h) accumulates 14 + 12 = 26 and becomes ready (deps = 0).
    expect(trace[3]?.nodes.h.deps).toBe(0);
    expect(trace[3]?.nodes.h.bufferSlot).toBe(26);
    expect(trace[3]?.nodes.h.contributions).toEqual([14, 12]);
    expect(trace[3]?.readyQueue).toEqual(["h"]);

    // After popping h, Acc(x) receives 26 * 3 = 78.
    expect(trace[4]?.nodes.x.bufferSlot).toBe(78);
    expect(trace[4]?.readyQueue).toEqual(["x"]);

    // Final step writes x.grad = 78 matching analytical derivative 36*2 + 6 = 78.
    expect(trace[5]?.xGrad).toBe(78);
    expect(trace[5]?.readyQueue).toEqual([]);
  });

  it("locates the pop step of any node", () => {
    const trace = simulateReadyQueueBackward();
    expect(popStepOf(trace, "y")).toBe(1);
    expect(popStepOf(trace, "b")).toBe(2);
    expect(popStepOf(trace, "a")).toBe(3);
    expect(popStepOf(trace, "h")).toBe(4);
    expect(popStepOf(trace, "x")).toBe(5);
  });
});
