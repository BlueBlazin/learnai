"""Tests for gpu-prefix-scan."""

from __future__ import annotations

import numpy as np

from learnai.judge import case, check
from learnai.kit import BankConflictAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUContext


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {"reset_counters", "fresh_counters"}


def _expected_exclusive(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.empty((0,), dtype=np.float32)
    inc = np.cumsum(x, dtype=np.float64)
    exc = np.empty_like(inc)
    exc[0] = 0.0
    exc[1:] = inc[:-1]
    return exc.astype(np.float32)


def _expected_inclusive(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.empty((0,), dtype=np.float32)
    return np.cumsum(x, dtype=np.float64).astype(np.float32)


@case("worked example (CPU): conflict-free index mapping and Blelloch bank check", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.conflict_free_index(0), 0, label="conflict_free_index(0)")
    check.equal(ctx.solution.conflict_free_index(31), 31, label="conflict_free_index(31)")
    check.equal(ctx.solution.conflict_free_index(32), 33, label="conflict_free_index(32)")
    check.equal(ctx.solution.conflict_free_index(63), 64, label="conflict_free_index(63)")
    check.equal(ctx.solution.conflict_free_index(64), 66, label="conflict_free_index(64)")
    check.equal(ctx.solution.conflict_free_index(511), 526, label="conflict_free_index(511)")

    # Verify all Blelloch strides on a 512-element block hit 1-way (zero) bank conflicts.
    # Catches no_padding_bank_conflict mutant (16-way conflict at offset=16).
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_ways = 0
    offset = 1
    d = 256
    while d >= 1:
        ai_words = [ctx.solution.conflict_free_index(offset * (2 * t + 1) - 1) for t in range(d)]
        bi_words = [ctx.solution.conflict_free_index(offset * (2 * t + 2) - 1) for t in range(d)]
        for start in range(0, d, 32):
            rep_a = analyzer.analyze_word_indices(ai_words[start : start + 32])
            rep_b = analyzer.analyze_word_indices(bi_words[start : start + 32])
            max_ways = max(max_ways, rep_a.ways, rep_b.ways)
        offset *= 2
        d //= 2

    check.at_most("max_bank_ways", max_ways, 1, unit="ways")


@case("worked example (WebGPU): single-block exclusive and inclusive scan", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([3.0, 1.0, 7.0, 0.0, 4.0, 1.0, 6.0, 3.0], dtype=np.float32)
    exp_exc = np.array([0.0, 3.0, 4.0, 11.0, 11.0, 15.0, 16.0, 22.0], dtype=np.float32)
    exp_inc = np.array([3.0, 4.0, 11.0, 11.0, 15.0, 16.0, 22.0, 25.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got_exc, np.ndarray),
            f"exclusive_scan_wgsl: expected np.ndarray, got {type(got_exc).__name__}",
        )
        check.shape(got_exc, exp_exc.shape, label="exclusive_scan_wgsl")
        check.allclose(got_exc, exp_exc, rtol=1e-5, atol=1e-5, label="worked exclusive scan")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.shape(got_inc, exp_inc.shape, label="inclusive_scan_wgsl")
        check.allclose(got_inc, exp_inc, rtol=1e-5, atol=1e-5, label="worked inclusive scan")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("conflict_free_index injectivity, compactness, and negative validation")
def conflict_free_properties(ctx):
    mapped = [ctx.solution.conflict_free_index(i) for i in range(512)]
    check.equal(len(set(mapped)), 512, label="distinct padded indices for 0..511")
    check.that(
        max(mapped) <= 527,
        f"conflict_free_index(511)={max(mapped)} exceeds compact 528-word buffer",
    )
    check.raises(ValueError, ctx.solution.conflict_free_index, -1, label="idx=-1")


@case("single-block scans across non-power-of-two lengths up to 512", requires="webgpu")
def gpu_single_block_lengths(ctx):
    # Catches forgot_clear_root and off_by_one_inclusive mutants.
    with GuardedWGPU() as gpu_ctx:
        for n in (1, 2, 3, 7, 32, 63, 128, 255, 256, 257, 511, 512):
            x = ctx.randn(n, scale=1.5)
            exp_exc = _expected_exclusive(x)
            exp_inc = _expected_inclusive(x)

            gpu_ctx.reset_counters()
            guard(ctx)
            got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_exc, (n,), label=f"exclusive shape n={n}")
            check.that(got_exc.dtype == np.float32, f"expected float32, got {got_exc.dtype}")
            check.allclose(got_exc, exp_exc, rtol=1e-4, atol=1e-4, label=f"exclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")

            gpu_ctx.reset_counters()
            guard(ctx)
            got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_inc, (n,), label=f"inclusive shape n={n}")
            check.that(got_inc.dtype == np.float32, f"expected float32, got {got_inc.dtype}")
            check.allclose(got_inc, exp_inc, rtol=1e-4, atol=1e-4, label=f"inclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("multi-block scans up to 4096 compose block offsets on GPU with 1 readback", requires="webgpu")
def gpu_multi_block_scans(ctx):
    # Catches missing_block_offsets, cpu_block_sums_readback, and cpu_numpy_cheat mutants.
    for n in (513, 1024, 1500, 4096):
        x = ctx.uniform(n, low=-1.0, high=1.0)
        exp_exc = _expected_exclusive(x)
        exp_inc = _expected_inclusive(x)

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_exc, (n,), label=f"multi-block exclusive shape n={n}")
            check.allclose(got_exc, exp_exc, rtol=1e-3, atol=1e-3, label=f"exclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", at_least=1, at_most=3, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_inc, (n,), label=f"multi-block inclusive shape n={n}")
            check.allclose(got_inc, exp_inc, rtol=1e-3, atol=1e-3, label=f"inclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", at_least=1, at_most=3, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("empty inputs and rank validation in scan functions", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_exc = ctx.solution.exclusive_scan_wgsl(np.empty((0,), dtype=np.float32), ctx=gpu_ctx)
        e_inc = ctx.solution.inclusive_scan_wgsl(np.empty((0,), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e_exc, (0,), label="empty exclusive")
        check.shape(e_inc, (0,), label="empty inclusive")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.exclusive_scan_wgsl,
        np.ones((2, 4), dtype=np.float32),
        label="2-D exclusive input",
    )
    check.raises(
        ValueError,
        ctx.solution.inclusive_scan_wgsl,
        np.ones((2, 4), dtype=np.float32),
        label="2-D inclusive input",
    )
