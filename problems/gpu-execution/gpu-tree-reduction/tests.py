"""Tests for gpu-tree-reduction."""

from __future__ import annotations

import numpy as np

from learnai.judge import case, check
from learnai.kit import BankConflictAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUContext


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {"reset_counters", "fresh_counters"}


@case("worked example (CPU): sequential reduction step for block_size=8 and 256", public=True)
def worked_example_cpu(ctx):
    left, right, active = ctx.solution.reduction_step_accesses(8, 4)
    check.equal(left, [0, 1, 2, 3, 0, 0, 0, 0], label="left_words(8, 4)")
    check.equal(right, [4, 5, 6, 7, 0, 0, 0, 0], label="right_words(8, 4)")
    check.equal(
        active,
        [True, True, True, True, False, False, False, False],
        label="active_mask(8, 4)",
    )

    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    l256, r256, m256 = ctx.solution.reduction_step_accesses(256, 128)
    for w in range(8):
        s = slice(w * 32, (w + 1) * 32)
        rep_l = analyzer.analyze_word_indices(l256[s], active_mask=m256[s])
        rep_r = analyzer.analyze_word_indices(r256[s], active_mask=m256[s])
        check.that(rep_l.conflict_free, f"warp {w} left read had {rep_l.ways}-way conflict")
        check.that(rep_r.conflict_free, f"warp {w} right read had {rep_r.ways}-way conflict")


@case("all 256-thread reduction steps have 1-way bank access and 0 divergence for stride >= 32", public=True)
def all_strides_hardware_checks(ctx):
    # Catches interleaved_divergent and interleaved_strided_bank_conflict mutants.
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_ways = 0
    divergent_warps_ge32 = 0

    stride = 128
    while stride >= 1:
        left, right, mask = ctx.solution.reduction_step_accesses(256, stride)
        check.equal(len(left), 256, label=f"len(left) stride={stride}")
        check.equal(len(right), 256, label=f"len(right) stride={stride}")
        check.equal(len(mask), 256, label=f"len(mask) stride={stride}")

        active_pairs = [(l_i, r_i) for l_i, r_i, m_i in zip(left, right, mask, strict=True) if m_i]
        check.equal(len(active_pairs), stride, label=f"active count stride={stride}")
        left_set = {l_i for l_i, _ in active_pairs}
        right_set = {r_i for _, r_i in active_pairs}
        check.equal(left_set, set(range(stride)), label=f"left targets stride={stride}")
        check.equal(
            right_set, set(range(stride, 2 * stride)), label=f"right sources stride={stride}"
        )

        for w in range(8):
            sl = slice(w * 32, (w + 1) * 32)
            w_mask = mask[sl]
            active_in_warp = sum(bool(v) for v in w_mask)
            if stride >= 32 and 0 < active_in_warp < 32:
                divergent_warps_ge32 += 1
            rep_l = analyzer.analyze_word_indices(left[sl], active_mask=w_mask)
            rep_r = analyzer.analyze_word_indices(right[sl], active_mask=w_mask)
            max_ways = max(max_ways, rep_l.ways, rep_r.ways)

        stride //= 2

    check.at_most("max_bank_ways", max_ways, 1, unit="ways")
    check.at_most("divergent_warps_ge32", divergent_warps_ge32, 0, unit="warps")


@case("worked example (WebGPU): row tree reduction in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([[1.0, 2.0, 3.0, 4.0], [-2.5, 5.0, 0.5, 1.0]], dtype=np.float32)
    expected = np.array([10.0, 4.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"block_reduce_sum: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="block_reduce_sum")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="worked example sums")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")


@case("reduction_step_accesses validation and smaller power-of-two blocks")
def reduction_step_validation(ctx):
    # Full sweep for block_size=64.
    for stride in (32, 16, 8, 4, 2, 1):
        left, right, mask = ctx.solution.reduction_step_accesses(64, stride)
        check.equal(left[:stride], list(range(stride)), label=f"left(64, {stride})")
        check.equal(right[:stride], list(range(stride, 2 * stride)), label=f"right(64, {stride})")
        check.equal(left[stride:], [0] * (64 - stride), label=f"inactive left(64, {stride})")
        check.equal(right[stride:], [0] * (64 - stride), label=f"inactive right(64, {stride})")
        check.equal(mask, [i < stride for i in range(64)], label=f"mask(64, {stride})")

    check.raises(ValueError, ctx.solution.reduction_step_accesses, 1, 1, label="block_size=1")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 6, 2, label="non-pow2 block")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 0, label="stride=0")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 3, label="non-pow2 stride")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 16, label="stride=block")


@case("WGSL tree reduction handles lengths across 1, 256, 512, and 768", requires="webgpu")
def gpu_varied_lengths(ctx):
    # Catches missing_second_half_load (N > 256) and missing_last_reduction_step (N >= 2).
    with GuardedWGPU() as gpu_ctx:
        for n_rows, n_cols in [
            (3, 1),
            (4, 2),
            (5, 7),
            (4, 32),
            (6, 127),
            (4, 255),
            (4, 256),
            (5, 257),
            (8, 384),
            (8, 512),
            (6, 768),
        ]:
            x = ctx.randn(n_rows, n_cols, scale=2.0)
            guard(ctx)
            got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
            check_guard()
            expected = x.sum(axis=1, dtype=np.float32)
            check.shape(got, (n_rows,), label=f"shape ({n_rows}, {n_cols})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"reduce ({n_rows}, {n_cols})")


@case("batched 64x512 reduction uses exactly 1 GPU dispatch and 1 readback", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches per_row_dispatches and cpu_numpy_cheat mutants.
    x = ctx.randn(64, 512, scale=1.5)
    expected = x.sum(axis=1, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="reduce (64, 512)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("empty inputs and rank validation in block_reduce_sum", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_rows = ctx.solution.block_reduce_sum(np.empty((0, 16), dtype=np.float32), ctx=gpu_ctx)
        e_cols = ctx.solution.block_reduce_sum(np.empty((5, 0), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e_rows, (0,), label="empty rows")
        check.allclose(e_cols, np.zeros(5, dtype=np.float32), label="zero cols")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.block_reduce_sum,
        np.ones(16, dtype=np.float32),
        label="1-D input",
    )
