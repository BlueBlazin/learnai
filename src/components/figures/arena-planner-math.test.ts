import { describe, expect, it } from "vitest";
import {
  ARENA_BUFFERS,
  ARENA_CHART_MAX_BYTES,
  alignUp,
  intervalsOverlap,
  planArena,
  verifyArenaPlan,
} from "./arena-planner-math";

describe("arena-planner math", () => {
  it("rounds byte counts up to hardware alignment boundaries", () => {
    expect(alignUp(0, 256)).toBe(0);
    expect(alignUp(1, 256)).toBe(256);
    expect(alignUp(256, 256)).toBe(256);
    expect(alignUp(300, 256)).toBe(512);
    expect(alignUp(300, 64)).toBe(320);
    expect(() => alignUp(-1, 64)).toThrow(RangeError);
    expect(() => alignUp(64, 0)).toThrow(RangeError);
  });

  it("checks closed-interval interference accurately", () => {
    expect(intervalsOverlap({ birth: 0, death: 1 }, { birth: 1, death: 2 })).toBe(true);
    expect(intervalsOverlap({ birth: 0, death: 1 }, { birth: 2, death: 3 })).toBe(false);
    expect(intervalsOverlap({ birth: 2, death: 4 }, { birth: 3, death: 3 })).toBe(true);
  });

  it("packs the 6 buffers tightly at 256-byte alignment with zero fragmentation", () => {
    const plan = planArena(ARENA_BUFFERS, "best-fit", 256);
    expect(verifyArenaPlan(ARENA_BUFFERS, plan)).toBe(true);
    expect(plan.naiveBytes).toBe(4608);
    expect(plan.totalBytes).toBe(2560);
    expect(plan.peakLiveAlignedBytes).toBe(2560);
    expect(plan.savedBytes).toBe(2048);
    expect(plan.savedPercent).toBeCloseTo((2048 / 4608) * 100, 5);

    const byName = new Map(plan.placements.map((p) => [p.name, p]));
    expect(byName.get("mlp_up")?.offset).toBe(0);
    expect(byName.get("qkv")?.offset).toBe(0);
    expect(byName.get("scores")?.offset).toBe(1536);
  });

  it("packs the 6 buffers tightly at 64-byte alignment with smaller padding overhead", () => {
    const plan = planArena(ARENA_BUFFERS, "best-fit", 64);
    expect(verifyArenaPlan(ARENA_BUFFERS, plan)).toBe(true);
    expect(plan.naiveBytes).toBe(4032);
    expect(plan.totalBytes).toBe(2240);
    expect(plan.peakLiveAlignedBytes).toBe(2240);
    expect(plan.savedBytes).toBe(1792);
    expect(plan.totalPaddingBytes).toBe(148);
  });

  it("stacks buffers sequentially with zero savings under naive bump allocation", () => {
    const naive256 = planArena(ARENA_BUFFERS, "naive", 256);
    expect(verifyArenaPlan(ARENA_BUFFERS, naive256)).toBe(true);
    expect(naive256.totalBytes).toBe(naive256.naiveBytes);
    expect(naive256.savedBytes).toBe(0);
    expect(naive256.savedPercent).toBe(0);
    expect(ARENA_CHART_MAX_BYTES).toBe(4608);

    const naive64 = planArena(ARENA_BUFFERS, "naive", 64);
    expect(verifyArenaPlan(ARENA_BUFFERS, naive64)).toBe(true);
    expect(naive64.totalBytes).toBe(4032);
    expect(naive64.savedBytes).toBe(0);
  });
});
