"""Tests for triton-tiled-gemm.

Verifies numerical correctness against float32 matrix multiplication, checks that
`swizzled_matmul_kernel` runs via `tritonshim` and calls `tl.dot`, verifies
`GROUP_SIZE_M` L2 tile reuse via `TileLoadTracker`, and checks trailing-group
swizzle alignment when `num_pid_m % GROUP_SIZE_M != 0`.
"""

from contextlib import contextmanager

import numpy as np
import torch

from learnai.judge import case, check
from learnai.kit import tritonshim as tl

KERNEL = "swizzled_matmul_kernel"
FN = "triton_matmul"


def the_kernel(ctx):
    kernel = getattr(ctx.solution, KERNEL)
    check.that(
        isinstance(kernel, tl.JITFunction),
        f"{KERNEL}: is not a kernel; decorate the function with @tl.jit",
    )
    return kernel


@contextmanager
def count_tl_dot():
    """Count calls to tl.dot inside the block."""
    orig = tl.dot
    counts = {"calls": 0}

    def wrapped(*args, **kwargs):
        counts["calls"] += 1
        return orig(*args, **kwargs)

    tl.dot = wrapped
    try:
        yield counts
    finally:
        tl.dot = orig


def ref_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)


def run_wrapper(
    ctx,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
    group_size_m: int = 4,
    label: str = FN,
):
    kernel = the_kernel(ctx)
    kernel.last = None
    a_orig = a.clone()
    b_orig = b.clone()
    with count_tl_dot() as dot_spy:
        out = ctx.solution.triton_matmul(
            a,
            b,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            group_size_m=group_size_m,
        )
    check.that(isinstance(out, torch.Tensor), f"{label}: returned a {type(out).__name__}")
    m, k = a.shape
    _, n = b.shape
    check.that(
        tuple(out.shape) == (m, n),
        f"{label}: got shape {tuple(out.shape)}, expected shape {(m, n)}",
    )
    check.that(
        out.dtype == a.dtype,
        f"{label}: got dtype {out.dtype}, expected dtype {a.dtype}",
    )
    check.that(bool(torch.equal(a, a_orig)), f"{label}: input a was modified in place")
    check.that(bool(torch.equal(b, b_orig)), f"{label}: input b was modified in place")
    check.allclose(
        out.numpy(),
        ref_matmul(a_orig.numpy(), b_orig.numpy()),
        rtol=1e-4,
        atol=1e-4,
        label=label,
    )
    info = kernel.last
    check.that(
        info is not None,
        f"{label}: {KERNEL} was not launched; the result must come from the Triton kernel",
    )
    expected_programs = tl.cdiv(m, block_m) * tl.cdiv(n, block_n)
    check.that(
        info.programs == expected_programs,
        f"{label}: launched {info.programs} programs, expected {expected_programs}",
    )
    check.that(
        info.elements_stored == m * n,
        f"{label}: stored {info.elements_stored} elements, expected {m * n}",
    )
    expected_dots = expected_programs * tl.cdiv(k, block_k)
    check.that(
        dot_spy["calls"] >= expected_dots,
        f"{label}: called tl.dot {dot_spy['calls']} times, expected at least {expected_dots}",
    )
    return out


# --------------------------------------------------------------------------------------
# Public cases
# --------------------------------------------------------------------------------------


@case("worked example: 18x18 times 18x20 with tail tiles", public=True)
def worked_example(ctx):
    m, k, n = 18, 18, 20
    a = np.zeros((m, k), dtype=np.float32)
    for r in range(m):
        a[r, r] = 2.0
    a[0, 17] = 1.0
    b = np.zeros((k, n), dtype=np.float32)
    b[:, 0] = 1.0
    for r in range(k):
        b[r, r] = float(r + 1)

    out = run_wrapper(
        ctx,
        torch.from_numpy(a),
        torch.from_numpy(b),
        block_m=16,
        block_n=16,
        block_k=16,
        group_size_m=2,
        label=f"{FN}(18x18 @ 18x20)",
    ).numpy()
    check.allclose(out[0, 0], 3.0, label="C[0, 0]")
    check.allclose(out[0, 17], 18.0, label="C[0, 17]")
    check.allclose(out[17, 0], 2.0, label="C[17, 0]")
    check.allclose(out[17, 17], 36.0, label="C[17, 17]")
    check.allclose(out[17, 18], 0.0, label="C[17, 18]")


@case("exact tile multiple: 32x32 times 32x48", public=True)
def exact_tile_multiple(ctx):
    a = torch.from_numpy(ctx.randn(32, 32))
    b = torch.from_numpy(ctx.randn(32, 48))
    run_wrapper(ctx, a, b, block_m=16, block_n=16, block_k=16, group_size_m=4)


@case("non-multiple shapes and 1x1x1 tiny matrix", public=True)
def non_multiple_shapes(ctx):
    # Catches missing_other_zero, no_k_mask, and no_group_clamp on edge shapes.
    for m, k, n in ((19, 25, 23), (35, 40, 17), (1, 1, 1)):
        a = torch.from_numpy(ctx.randn(m, k))
        b = torch.from_numpy(ctx.randn(k, n))
        run_wrapper(
            ctx,
            a,
            b,
            block_m=16,
            block_n=16,
            block_k=16,
            group_size_m=4,
            label=f"{FN}({m}x{k} @ {k}x{n})",
        )


@case("L2 cache reuse: GROUP_SIZE_M=4 beats row-major PIDs on 128x128x32", public=True)
def l2_swizzle_cost(ctx):
    # Catches row_major_pids: row-major gets 43.75% (144 misses) vs swizzled 81.25% (48 misses).
    m, n, k = 128, 128, 32
    a = torch.from_numpy(ctx.randn(m, k))
    b = torch.from_numpy(ctx.randn(k, n))
    with tl.TileLoadTracker(l2_lines=16, ordered=True) as tracker:
        run_wrapper(
            ctx,
            a,
            b,
            block_m=16,
            block_n=16,
            block_k=16,
            group_size_m=4,
            label=f"{FN}(128x32 @ 32x128, G=4)",
        )
    hits, misses, hit_rate = tracker.l2_stats(capacity_tiles=16)
    ctx.metric("l2_hit_rate", round(hit_rate, 4), limit=0.75, higher_is_better=True)
    check.at_most("l2_misses", misses, 64, unit="tiles")
    check.that(
        hit_rate >= 0.75,
        f"l2_hit_rate: {hit_rate:.4f} is below the minimum of 0.7500",
        f"16-tile LRU L2 cache saw {hits} hits and {misses} misses across {hits + misses} tile "
        "loads (row-major PIDs get 0.4375 / 144 misses; GROUP_SIZE_M=4 gets 0.8125 / 48 misses).",
    )


# --------------------------------------------------------------------------------------
# Hidden cases
# --------------------------------------------------------------------------------------


@case("trailing group: num_pid_m % GROUP_SIZE_M != 0 clamp and alignment")
def trailing_group_clamp_and_order(ctx):
    # M=105 -> num_pid_m=7, N=73 -> num_pid_n=5, GROUP_SIZE_M=4.
    # Group 0 covers pids 0..19 (num_pid_in_group=20).
    # Trailing group 1 covers pids 20..34 with group_size_m=3 (20 % 3 = 2 != 0).
    # Catches no_group_clamp (missing tiles / NaN) and missing_inner_mod (shifted pid_m order).
    m, n, k = 105, 73, 16
    a = torch.from_numpy(ctx.randn(m, k))
    b = torch.from_numpy(ctx.randn(k, n))
    with tl.TileLoadTracker(ordered=True) as tracker:
        run_wrapper(
            ctx,
            a,
            b,
            block_m=16,
            block_n=16,
            block_k=16,
            group_size_m=4,
            label=f"{FN}(105x16 @ 16x73, G=4)",
        )
    a_events = tracker.events_for("a_ptr")
    if not a_events:
        a_events = tracker.events_for(a)
    check.that(
        len(a_events) == 35,
        f"trailing_group: expected 35 A-tile loads, got {len(a_events)}",
    )
    got_trailing_pid_m = [e.min_offset // (16 * k) for e in a_events[20:35]]
    want_trailing_pid_m = [4 + ((pid % 20) % 3) for pid in range(20, 35)]
    check.equal(
        got_trailing_pid_m,
        want_trailing_pid_m,
        label="trailing group pid_m order (pids 20..34)",
    )


@case("direct kernel launch on read-only inputs and NaN-initialized output")
def direct_kernel_launch(ctx):
    kernel = the_kernel(ctx)
    m, k, n = 50, 37, 45
    a = np.ascontiguousarray(ctx.randn(m, k))
    b = np.ascontiguousarray(ctx.randn(k, n))
    a_copy, b_copy = a.copy(), b.copy()
    a.setflags(write=False)
    b.setflags(write=False)
    c = np.full((m, n), np.nan, dtype=np.float32)
    grid = (tl.cdiv(m, 16) * tl.cdiv(n, 16),)
    info = tl.launch(
        kernel,
        grid,
        a,
        b,
        c,
        m,
        n,
        k,
        k,
        1,
        n,
        1,
        n,
        1,
        BLOCK_M=16,
        BLOCK_N=16,
        BLOCK_K=16,
        GROUP_SIZE_M=4,
    )
    check.allclose(c, ref_matmul(a_copy, b_copy), rtol=1e-4, atol=1e-4, label=KERNEL)
    check.equal(info.elements_stored, m * n, label="elements stored")


@case("rectangular block shapes: 32x16x32 and 16x32x16")
def rectangular_blocks(ctx):
    a1 = torch.from_numpy(ctx.randn(50, 45))
    b1 = torch.from_numpy(ctx.randn(45, 37))
    run_wrapper(ctx, a1, b1, block_m=32, block_n=16, block_k=32, group_size_m=2)

    a2 = torch.from_numpy(ctx.randn(67, 20))
    b2 = torch.from_numpy(ctx.randn(20, 70))
    run_wrapper(ctx, a2, b2, block_m=16, block_n=32, block_k=16, group_size_m=4)


@case("strided non-contiguous input views")
def strided_inputs(ctx):
    a_big = torch.from_numpy(ctx.randn(34, 40))
    b_big = torch.from_numpy(ctx.randn(35, 20))
    run_wrapper(ctx, a_big[:, ::2], b_big.T, block_m=16, block_n=16, block_k=16, group_size_m=3)


@case("group_size_m sweep: 1, 2, 4, and 8 on varied shapes")
def group_size_sweep(ctx):
    configs = (
        (17, 19, 33, 1),
        (48, 48, 32, 2),
        (65, 33, 50, 4),
        (50, 20, 40, 8),
    )
    for m, k, n, g in configs:
        a = torch.from_numpy(ctx.randn(m, k, scale=2.0))
        b = torch.from_numpy(ctx.randn(k, n, scale=0.5))
        run_wrapper(
            ctx,
            a,
            b,
            block_m=16,
            block_n=16,
            block_k=16,
            group_size_m=g,
            label=f"{FN}({m}x{k} @ {k}x{n}, G={g})",
        )
