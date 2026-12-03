"""Tests for gpu-register-tiling."""

from __future__ import annotations

import numpy as np

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUContext, compare_kernels


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {"reset_counters", "fresh_counters"}


@case("worked example (CPU): coarsened_grid sizing for 4 elements per thread", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.coarsened_grid(0), 0, label="n=0")
    check.equal(ctx.solution.coarsened_grid(1), 1, label="n=1")
    check.equal(ctx.solution.coarsened_grid(1024), 1, label="n=1024")
    check.equal(ctx.solution.coarsened_grid(1025), 2, label="n=1025")
    check.equal(ctx.solution.coarsened_grid(4_194_304), 4096, label="n=4194304")


@case("worked example (WebGPU): fused vec4 AXPY + bias + ReLU with scalar tail", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    a = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 4.0], dtype=np.float32)
    x = np.array([1.0, 4.0, 6.0, -2.0, -3.0, 0.25], dtype=np.float32)
    bias = np.array([-0.5, 1.0, -4.0, 7.0, -1.0, -2.0], dtype=np.float32)
    expected = np.array([1.5, 0.0, 0.0, 1.0, 5.0, 0.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.fused_axpy_bias_relu_vec4(a.copy(), x.copy(), bias.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"fused_axpy_bias_relu_vec4: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="worked example output")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="worked example values")
        check.that(
            gpu_ctx.counters.dispatches == 1,
            f"fused_axpy_bias_relu_vec4: expected 1 GPU dispatch, got {gpu_ctx.counters.dispatches}",
        )


@case("coarsened_grid custom parameters and input validation")
def coarsened_grid_validation(ctx):
    # Catches wrong_coarsened_grid mutant.
    check.equal(ctx.solution.coarsened_grid(2048, block_size=128, elems_per_thread=4), 4, label="2048/(128*4)")
    check.equal(ctx.solution.coarsened_grid(2049, block_size=128, elems_per_thread=4), 5, label="2049/(128*4)")
    check.equal(ctx.solution.coarsened_grid(1000, block_size=64, elems_per_thread=16), 1, label="1000/(64*16)")
    check.equal(ctx.solution.coarsened_grid(1025, block_size=64, elems_per_thread=16), 2, label="1025/(64*16)")

    check.raises(ValueError, ctx.solution.coarsened_grid, -1, label="n < 0")
    check.raises(ValueError, ctx.solution.coarsened_grid, 16, 0, 4, label="block_size=0")
    check.raises(ValueError, ctx.solution.coarsened_grid, 16, 256, 0, label="elems_per_thread=0")


@case("vec4 kernel handles arbitrary non-multiple-of-4 tails and single fused dispatch", requires="webgpu")
def gpu_tails_and_fusion(ctx):
    # Catches drops_scalar_tail, missing_relu, unfused_three_dispatches, and cpu_numpy_cheat.
    for n in (1, 2, 3, 4, 5, 7, 15, 1023, 1024, 1025, 4099, 16_387):
        a = ctx.randn(n, scale=2.0)
        x = ctx.randn(n, scale=2.0)
        bias = ctx.randn(n, scale=1.5)
        expected = np.maximum(a * x + bias, np.float32(0.0)).astype(np.float32)

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got = ctx.solution.fused_axpy_bias_relu_vec4(a.copy(), x.copy(), bias.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (n,), label=f"shape n={n}")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-5, atol=1e-5, label=f"fused vec4 n={n}")
            check.that(
                gpu_ctx.counters.dispatches == 1,
                f"fused_axpy_bias_relu_vec4 (n={n}): must fuse into 1 GPU dispatch, got {gpu_ctx.counters.dispatches}",
            )


@case("empty arrays and shape validation in fused_axpy_bias_relu_vec4", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        empty = np.empty((0,), dtype=np.float32)
        guard(ctx)
        got = ctx.solution.fused_axpy_bias_relu_vec4(empty, empty, empty, ctx=gpu_ctx)
        check_guard()
        check.shape(got, (0,), label="empty output")
        check.that(
            gpu_ctx.counters.dispatches == 0,
            f"empty input should use 0 dispatches, got {gpu_ctx.counters.dispatches}",
        )

    ones4 = np.ones(4, dtype=np.float32)
    ones5 = np.ones(5, dtype=np.float32)
    check.raises(
        ValueError,
        ctx.solution.fused_axpy_bias_relu_vec4,
        ones4,
        ones5,
        ones4,
        label="mismatched shapes",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_axpy_bias_relu_vec4,
        np.ones((2, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
        label="2-D inputs",
    )


@case("GPU register-tiled vec4 kernel runs within 3x of reference on 4,194,304 floats", requires="webgpu")
def gpu_vec4_speed(ctx):
    # Catches single_workgroup_slow mutant (> 8x slower) with generous 3.0x headroom over reference.
    n = 4_194_304
    a = ctx.randn(n, scale=1.5)
    x = ctx.randn(n, scale=1.5)
    bias = ctx.randn(n, scale=0.5)
    expected = np.maximum(a * x + bias, np.float32(0.0)).astype(np.float32)

    with WGPUContext() as gpu_ctx:
        got = ctx.solution.fused_axpy_bias_relu_vec4(a, x, bias, ctx=gpu_ctx)
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="4M correctness")

        cand_ms, base_ms, ratio = compare_kernels(
            lambda: ctx.solution.fused_axpy_bias_relu_vec4(a, x, bias, ctx=gpu_ctx),
            lambda: ctx.reference.fused_axpy_bias_relu_vec4(a, x, bias, ctx=gpu_ctx),
            warmup=2,
            repeats=5,
            sync_fn=gpu_ctx.sync,
        )
        check.at_most("slowdown", ratio, 3.0, unit="x")
        ctx.metric("candidate_ms", cand_ms, "ms")
        ctx.metric("reference_ms", base_ms, "ms")
