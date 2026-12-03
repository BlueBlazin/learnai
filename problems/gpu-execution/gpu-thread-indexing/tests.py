"""Tests for gpu-thread-indexing."""

from __future__ import annotations

from dataclasses import asdict

from learnai.judge import case, check
from learnai.kit.gpumodel import GPUSpec, OccupancyModel, RooflineModel


def _check_occupancy_dict(got, expected, label):
    check.that(isinstance(got, dict), f"{label}: expected dict, got {type(got).__name__}")
    check.equal(set(got.keys()), set(expected.keys()), label=f"{label} keys")
    for k, exp in expected.items():
        if isinstance(exp, float):
            check.allclose(got[k], exp, rtol=1e-6, atol=1e-9, label=f"{label}[{k!r}]")
        else:
            check.equal(got[k], exp, label=f"{label}[{k!r}]")


def _check_roofline_dict(got, expected, label):
    check.that(isinstance(got, dict), f"{label}: expected dict, got {type(got).__name__}")
    check.equal(set(got.keys()), set(expected.keys()), label=f"{label} keys")
    for k, exp in expected.items():
        if isinstance(exp, float):
            check.allclose(got[k], exp, rtol=1e-6, atol=1e-9, label=f"{label}[{k!r}]")
        else:
            check.equal(got[k], exp, label=f"{label}[{k!r}]")


@case("worked example: grid, A100 occupancy, and H100 roofline", public=True)
def worked_example(ctx):
    grid = ctx.solution.grid_dims((1000, 33), (256, 16))
    check.equal(grid, (4, 3), label="grid_dims((1000, 33), (256, 16))")

    occ = ctx.solution.compute_occupancy(GPUSpec.A100, 256, 64, 32768)
    _check_occupancy_dict(
        occ,
        {
            "warps_per_block": 8,
            "blocks_by_warps": 8,
            "blocks_by_regs": 4,
            "blocks_by_smem": 5,
            "active_blocks": 4,
            "active_warps": 32,
            "occupancy": 0.5,
            "limiter": "registers",
        },
        label="A100 occupancy",
    )

    mem_rf = ctx.solution.roofline_attainable(1e12, 1e11, 67e12, 3.35e12)
    _check_roofline_dict(
        mem_rf,
        {
            "arithmetic_intensity": 10.0,
            "ridge_point": 20.0,
            "attainable_flops_per_s": 33.5e12,
            "bound": "memory",
        },
        label="H100 memory-bound roofline",
    )

    comp_rf = ctx.solution.roofline_attainable(5e12, 1e11, 67e12, 3.35e12)
    _check_roofline_dict(
        comp_rf,
        {
            "arithmetic_intensity": 50.0,
            "ridge_point": 20.0,
            "attainable_flops_per_s": 67.0e12,
            "bound": "compute",
        },
        label="H100 compute-bound roofline",
    )


@case("grid_dims covers exact multiples, remainders, and zero dimensions", public=True)
def grid_dims_edges(ctx):
    # Catches floor_grid_dims mutant on non-multiples.
    check.equal(ctx.solution.grid_dims((256,), (256,)), (1,), label="exact 1-D multiple")
    check.equal(ctx.solution.grid_dims((257,), (256,)), (2,), label="1-D remainder")
    check.equal(ctx.solution.grid_dims((0, 17, 64), (16, 16, 32)), (0, 2, 2), label="3-D with zero")
    check.raises(ValueError, ctx.solution.grid_dims, (), (), label="empty shape")
    check.raises(ValueError, ctx.solution.grid_dims, (16, 16), (16,), label="length mismatch")
    check.raises(ValueError, ctx.solution.grid_dims, (-1,), (16,), label="negative shape")
    check.raises(ValueError, ctx.solution.grid_dims, (16,), (0,), label="zero block")


@case("all four occupancy limiters on A100 and H100", public=True)
def occupancy_limiters(ctx):
    configs = [
        # Warp-limited: 256 threads, 32 regs, 0 smem -> 8 blocks, 100% occupancy.
        (GPUSpec.A100, 256, 32, 0),
        # Register-limited: 256 threads, 64 regs, 0 smem -> 4 blocks, 50% occupancy.
        (GPUSpec.A100, 256, 64, 0),
        # Shared-memory-limited: 64 KB/block -> 2 blocks on A100 (164 KB), 3 on H100 (228 KB).
        (GPUSpec.A100, 256, 32, 64 * 1024),
        (GPUSpec.H100, 256, 32, 64 * 1024),
        # Block-count-limited (catches ignores_max_blocks_per_sm and wrong_limiter_zero_smem).
        (GPUSpec.A100, 32, 16, 0),
        (GPUSpec.H100, 32, 0, 0),
    ]
    for spec, tpb, rpt, smem in configs:
        got = ctx.solution.compute_occupancy(spec, tpb, rpt, smem)
        exp = asdict(OccupancyModel.compute(spec, tpb, rpt, smem))
        _check_occupancy_dict(got, exp, label=f"{spec.name}({tpb}, {rpt}, {smem})")


@case("non-multiple-of-32 block sizes round registers up to full warps")
def partial_warp_registers(ctx):
    # Catches unrounded_warps_regs mutant: 40 threads takes 2 warps (64 threads of regs).
    # With 128 regs/thread: 2*32*128 = 8192 regs/block -> 8 blocks (not 65536 // 5120 = 12).
    for tpb, rpt in [(40, 128), (100, 64), (33, 96), (500, 32)]:
        got = ctx.solution.compute_occupancy(GPUSpec.A100, tpb, rpt, 0)
        exp = asdict(OccupancyModel.compute(GPUSpec.A100, tpb, rpt, 0))
        _check_occupancy_dict(got, exp, label=f"partial warp ({tpb}, {rpt})")


@case("shared memory exceeding SM capacity gives zero occupancy and error validation")
def occupancy_extremes_and_errors(ctx):
    # Oversized shared memory -> 0 active blocks, 0.0 occupancy, limiter "shared_memory".
    got = ctx.solution.compute_occupancy(GPUSpec.A100, 128, 32, 200 * 1024)
    exp = asdict(OccupancyModel.compute(GPUSpec.A100, 128, 32, 200 * 1024))
    _check_occupancy_dict(got, exp, label="oversized smem")

    # Tie between warps and registers (both 8 blocks) prefers "warps".
    tie_wr = ctx.solution.compute_occupancy(GPUSpec.A100, 256, 32, 0)
    check.equal(tie_wr["limiter"], "warps", label="tie warps vs regs")

    # Tie between registers and shared memory (both 4 blocks) prefers "registers".
    tie_rs = ctx.solution.compute_occupancy(GPUSpec.A100, 256, 64, 40 * 1024)
    exp_rs = asdict(OccupancyModel.compute(GPUSpec.A100, 256, 64, 40 * 1024))
    _check_occupancy_dict(tie_rs, exp_rs, label="tie regs vs smem")

    # Ties against max_blocks_per_sm (32) must prefer warps, registers, and shared_memory over "blocks".
    for spec, tpb, rpt, smem, expected_limiter in [
        (GPUSpec.A100, 64, 16, 0, "warps"),
        (GPUSpec.A100, 32, 64, 0, "registers"),
        (GPUSpec.A100, 32, 16, 5120, "shared_memory"),
    ]:
        got_tie = ctx.solution.compute_occupancy(spec, tpb, rpt, smem)
        exp_tie = asdict(OccupancyModel.compute(spec, tpb, rpt, smem))
        check.equal(exp_tie["limiter"], expected_limiter, label=f"oracle tie ({tpb}, {rpt}, {smem})")
        _check_occupancy_dict(got_tie, exp_tie, label=f"tie vs max_blocks ({tpb}, {rpt}, {smem})")

    check.raises(ValueError, ctx.solution.compute_occupancy, GPUSpec.A100, 0, 32, 0, label="tpb=0")
    check.raises(
        ValueError, ctx.solution.compute_occupancy, GPUSpec.A100, 2048, 32, 0, label="tpb>max"
    )
    check.raises(ValueError, ctx.solution.compute_occupancy, GPUSpec.A100, 64, -1, 0, label="regs<0")
    check.raises(
        ValueError, ctx.solution.compute_occupancy, GPUSpec.A100, 64, 256, 0, label="regs>255"
    )
    check.raises(
        ValueError, ctx.solution.compute_occupancy, GPUSpec.A100, 64, 32, -16, label="smem<0"
    )


@case("roofline ridge boundary, zero FLOPs, and invalid inputs")
def roofline_boundaries(ctx):
    # Exactly at ridge point -> compute-bound (catches roofline_uncapped and < vs <= swap).
    at_ridge = ctx.solution.roofline_attainable(20.0, 1.0, 67e12, 3.35e12)
    exp_ridge = asdict(RooflineModel.evaluate(20.0, 1.0, 67e12, 3.35e12))
    _check_roofline_dict(at_ridge, exp_ridge, label="at ridge point")

    # Zero FLOPs -> AI = 0, memory-bound, 0 attainable.
    zero_f = ctx.solution.roofline_attainable(0.0, 1024.0, 19.5e12, 2.0e12)
    exp_z = asdict(RooflineModel.evaluate(0.0, 1024.0, 19.5e12, 2.0e12))
    _check_roofline_dict(zero_f, exp_z, label="zero flops")

    # Deeply compute-bound GEMM (catches roofline_uncapped).
    gemm = ctx.solution.roofline_attainable(2.0 * 4096**3, 3 * 4 * 4096**2, 495e12, 3.35e12)
    exp_g = asdict(RooflineModel.evaluate(2.0 * 4096**3, 3 * 4 * 4096**2, 495e12, 3.35e12))
    _check_roofline_dict(gemm, exp_g, label="compute-bound GEMM")

    check.raises(ValueError, ctx.solution.roofline_attainable, -1.0, 10.0, 1e12, 1e11, label="f<0")
    check.raises(ValueError, ctx.solution.roofline_attainable, 10.0, 0.0, 1e12, 1e11, label="b=0")
    check.raises(ValueError, ctx.solution.roofline_attainable, 10.0, 10.0, 0.0, 1e11, label="pf=0")
    check.raises(ValueError, ctx.solution.roofline_attainable, 10.0, 10.0, 1e12, 0.0, label="pb=0")


@case("property: grid coverage, occupancy monotonicity, and roofline cap")
def properties(ctx):
    specs = (GPUSpec.A100, GPUSpec.H100)

    def prop(rng):
        ndim = int(rng.integers(1, 4))
        shape = tuple(int(v) for v in rng.integers(1, 4096, size=ndim))
        block = tuple(int(v) for v in rng.integers(1, 513, size=ndim))
        grid = ctx.solution.grid_dims(shape, block)
        check.equal(len(grid), ndim, label="grid rank")
        for s, b, g in zip(shape, block, grid, strict=True):
            check.that(g * b >= s, f"grid {g} * block {b} does not cover shape {s}")
            check.that((g - 1) * b < s, f"grid {g} is larger than minimal cover for {s}, {b}")

        spec = specs[int(rng.integers(0, len(specs)))]
        tpb = int(rng.integers(1, spec.max_threads_per_block + 1))
        rpt = int(rng.integers(0, spec.max_regs_per_thread + 1))
        smem = int(rng.integers(0, spec.smem_per_sm_bytes + 1))
        rep = ctx.solution.compute_occupancy(spec, tpb, rpt, smem)
        exp = asdict(OccupancyModel.compute(spec, tpb, rpt, smem))
        _check_occupancy_dict(rep, exp, label="random occupancy")
        check.that(0.0 <= rep["occupancy"] <= 1.0, f"occupancy out of [0, 1]: {rep['occupancy']}")
        # Adding shared memory must not increase occupancy.
        rep_more = ctx.solution.compute_occupancy(spec, tpb, rpt, smem + 8192)
        check.that(
            rep_more["occupancy"] <= rep["occupancy"] + 1e-12,
            f"occupancy increased when shared memory grew: {rep['occupancy']} -> {rep_more['occupancy']}",
        )

        flops = float(10.0 ** rng.uniform(6, 15))
        b_moved = float(10.0 ** rng.uniform(5, 13))
        peak_f = spec.peak_fp32_flops_per_s
        peak_bw = spec.peak_bw_bytes_per_s
        rf = ctx.solution.roofline_attainable(flops, b_moved, peak_f, peak_bw)
        check.that(
            rf["attainable_flops_per_s"] <= peak_f * (1.0 + 1e-9),
            f"attainable {rf['attainable_flops_per_s']} exceeded peak {peak_f}",
        )
        rf2 = ctx.solution.roofline_attainable(2.0 * flops, b_moved, peak_f, peak_bw)
        check.that(
            rf2["attainable_flops_per_s"] >= rf["attainable_flops_per_s"] * (1.0 - 1e-9),
            "doubling FLOPs reduced attainable throughput",
        )

    check.forall(prop, trials=25)
