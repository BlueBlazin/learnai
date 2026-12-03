"""Tests for gpu-shared-transpose."""

from __future__ import annotations

import numpy as np

from learnai.judge import case, check
from learnai.kit import BankConflictAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUContext, compare_kernels


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {"reset_counters", "fresh_counters"}


@case("worked example (CPU): +1-padded 32x32 tile has 1-way bank conflicts", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.shared_tile_word_index(0, 0, 32), 0, label="(0, 0) in 32x32")
    check.equal(ctx.solution.shared_tile_word_index(1, 0, 32), 33, label="(1, 0) in 32x32")
    check.equal(ctx.solution.shared_tile_word_index(2, 5, 16), 39, label="(2, 5) in 16x16")

    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_row_ways = 0
    for r in range(32):
        words = [ctx.solution.shared_tile_word_index(r, c, 32) for c in range(32)]
        rep = analyzer.analyze_word_indices(words)
        max_row_ways = max(max_row_ways, rep.ways)

    max_col_ways = 0
    for c in range(32):
        words = [ctx.solution.shared_tile_word_index(r, c, 32) for r in range(32)]
        rep = analyzer.analyze_word_indices(words)
        max_col_ways = max(max_col_ways, rep.ways)

    check.equal(max_row_ways, 1, label="32x32 row bank ways")
    check.at_most("column_bank_ways", max_col_ways, 1, unit="ways")


@case("16x16 tile bank conflicts, compactness, and bounds validation", public=True)
def tile_16_and_validation(ctx):
    # Catches unpadded_tile_index on 16x16 too (16*r + c hits 8-way conflicts on 32 banks).
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    seen: set[int] = set()
    for r in range(16):
        for c in range(16):
            idx = ctx.solution.shared_tile_word_index(r, c, 16)
            check.that(
                0 <= idx < 16 * 17,
                f"shared_tile_word_index({r}, {c}, 16)={idx} outside compact [0, 272)",
            )
            seen.add(idx)
    check.equal(len(seen), 256, label="distinct word indices in 16x16 tile")

    for c in range(16):
        words = [ctx.solution.shared_tile_word_index(r, c, 16) for r in range(16)]
        rep = analyzer.analyze_word_indices(words)
        check.equal(rep.ways, 1, label=f"16x16 column {c} bank ways")

    check.raises(ValueError, ctx.solution.shared_tile_word_index, -1, 0, 16, label="row < 0")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 16, 0, 16, label="row >= dim")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 0, 16, 16, label="col >= dim")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 0, 0, 0, label="tile_dim <= 0")


@case("worked example (WebGPU): 3x4 tiled WGSL transpose in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        dtype=np.float32,
    )
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"transpose_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="transpose_wgsl")
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="worked example transpose")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")


@case("non-multiple and rectangular shapes match exact transpose", requires="webgpu")
def gpu_non_multiple_shapes(ctx):
    # Catches swapped_output_tile_coords, missing_output_bounds, and non_uniform_barrier.
    shapes = [(1, 1), (1, 35), (35, 1), (16, 16), (17, 35), (32, 32), (129, 257), (512, 512)]
    with GuardedWGPU() as gpu_ctx:
        for shape in shapes:
            x = ctx.randn(*shape, scale=5.0)
            guard(ctx)
            got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            expected = np.ascontiguousarray(x.T, dtype=np.float32)
            check.shape(got, expected.shape, label=f"shape {shape}")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-6, atol=1e-6, label=f"transpose {shape}")


@case("single GPU dispatch and readback on rectangular matrix", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches cpu_numpy_cheat and multi-dispatch implementations.
    x = ctx.randn(129, 257, scale=2.0)
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="transpose (129, 257)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("empty matrices and rank validation in transpose_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e1 = ctx.solution.transpose_wgsl(np.empty((0, 16), dtype=np.float32), ctx=gpu_ctx)
        e2 = ctx.solution.transpose_wgsl(np.empty((16, 0), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e1, (16, 0), label="empty rows")
        check.shape(e2, (0, 16), label="empty cols")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.transpose_wgsl,
        np.ones(16, dtype=np.float32),
        label="1-D input",
    )


@case("GPU tiled transpose runs within 3x of the reference on 1024x1024", requires="webgpu")
def gpu_transpose_speed(ctx):
    # Catches single_workgroup_slow (~10x slower) while giving 3x headroom over reference (~1.0x).
    x = ctx.randn(1024, 1024)
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with WGPUContext() as gpu_ctx:
        got = ctx.solution.transpose_wgsl(x, ctx=gpu_ctx)
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="1024x1024 correctness")

        cand_ms, base_ms, ratio = compare_kernels(
            lambda: ctx.solution.transpose_wgsl(x, ctx=gpu_ctx),
            lambda: ctx.reference.transpose_wgsl(x, ctx=gpu_ctx),
            warmup=2,
            repeats=5,
            sync_fn=gpu_ctx.sync,
        )
        check.at_most("slowdown", ratio, 3.0, unit="x")
        ctx.metric("candidate_ms", cand_ms, "ms")
        ctx.metric("reference_ms", base_ms, "ms")
