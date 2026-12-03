"""Tests for triton-flash-attention.

Verifies FlashAttention-2 numerical accuracy against PyTorch
`F.scaled_dot_product_attention`, checks online softmax rescaling on high-magnitude
scores, checks `tl.dot` usage, and verifies strict causal tile skipping via
`TileLoadTracker` (`k_tile_loads` and `v_tile_loads` equal the exact lower-triangular
block count).
"""

import math
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

from learnai.judge import case, check
from learnai.kit import tritonshim as tl

KERNEL = "flash_attn_fwd_kernel"
FN = "triton_flash_attention"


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


def expected_kv_tiles(seq_len: int, block_m: int, block_n: int, causal: bool) -> int:
    """Exact number of KV tiles per (batch, head) slice under strict causal tile skipping."""
    n_q = tl.cdiv(seq_len, block_m)
    if not causal:
        return n_q * tl.cdiv(seq_len, block_n)
    total = 0
    for pid_m in range(n_q):
        hi = min((pid_m + 1) * block_m, seq_len)
        total += tl.cdiv(hi, block_n)
    return total


def run_wrapper(
    ctx,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = False,
    scale: float | None = None,
    block_m: int = 16,
    block_n: int = 16,
    label: str = FN,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    tracker: tl.TileLoadTracker | None = None,
):
    kernel = the_kernel(ctx)
    kernel.last = None
    q_orig, k_orig, v_orig = q.clone(), k.clone(), v.clone()

    with count_tl_dot() as dot_spy:
        if tracker is not None:
            with tracker:
                out = ctx.solution.triton_flash_attention(
                    q, k, v, causal=causal, scale=scale, block_m=block_m, block_n=block_n
                )
        else:
            out = ctx.solution.triton_flash_attention(
                q, k, v, causal=causal, scale=scale, block_m=block_m, block_n=block_n
            )

    check.that(isinstance(out, torch.Tensor), f"{label}: returned a {type(out).__name__}")
    check.that(
        tuple(out.shape) == tuple(q_orig.shape),
        f"{label}: got shape {tuple(out.shape)}, expected shape {tuple(q_orig.shape)}",
    )
    check.that(
        out.dtype == q_orig.dtype,
        f"{label}: got dtype {out.dtype}, expected dtype {q_orig.dtype}",
    )
    check.that(bool(torch.equal(q, q_orig)), f"{label}: q was modified in place")
    check.that(bool(torch.equal(k, k_orig)), f"{label}: k was modified in place")
    check.that(bool(torch.equal(v, v_orig)), f"{label}: v was modified in place")

    ref = F.scaled_dot_product_attention(
        q_orig, k_orig, v_orig, is_causal=causal, scale=scale
    ).numpy()
    check.allclose(out.numpy(), ref, rtol=rtol, atol=atol, label=label)

    info = kernel.last
    check.that(
        info is not None,
        f"{label}: {KERNEL} was not launched; attention must run inside the Triton kernel",
    )
    b, h, s, _ = q_orig.shape
    expected_progs = tl.cdiv(s, block_m) * b * h
    check.that(
        info.programs == expected_progs,
        f"{label}: launched {info.programs} programs, expected {expected_progs}",
    )
    min_dots = 2 * b * h * expected_kv_tiles(s, block_m, block_n, causal)
    check.that(
        dot_spy["calls"] >= min_dots,
        f"{label}: called tl.dot {dot_spy['calls']} times, expected at least {min_dots}",
    )
    return out, dot_spy["calls"]


# --------------------------------------------------------------------------------------
# Public cases
# --------------------------------------------------------------------------------------


@case("worked example: S=3, D=16, causal=True, scale=1.0", public=True)
def worked_example(ctx):
    q = torch.zeros((1, 1, 3, 16), dtype=torch.float32)
    k = torch.zeros((1, 1, 3, 16), dtype=torch.float32)
    v = torch.zeros((1, 1, 3, 16), dtype=torch.float32)
    q[0, 0, :, 0] = torch.tensor([1.0, 1.0, 1.0])
    k[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0])
    v[0, 0, :, 0] = torch.tensor([10.0, 20.0, 30.0])
    v[0, 0, :, 1] = torch.tensor([1.0, 0.0, 1.0])

    out, _ = run_wrapper(
        ctx,
        q,
        k,
        v,
        causal=True,
        scale=1.0,
        block_m=16,
        block_n=16,
        label=f"{FN}(worked example)",
    )
    got = out.numpy()[0, 0, :, :2]
    want = np.array(
        [[10.0, 1.0], [17.310586, 0.268941], [25.752104, 0.755272]],
        dtype=np.float32,
    )
    check.allclose(got, want, rtol=1e-4, atol=1e-4, label="worked output[:, :2]")


@case("full and causal attention on tile-multiple shape (2, 2, 32, 16)", public=True)
def full_and_causal_multiple(ctx):
    q = torch.from_numpy(ctx.randn(2, 2, 32, 16))
    k = torch.from_numpy(ctx.randn(2, 2, 32, 16))
    v = torch.from_numpy(ctx.randn(2, 2, 32, 16))
    run_wrapper(ctx, q, k, v, causal=False, label=f"{FN}(2x2x32x16, full)")
    run_wrapper(ctx, q, k, v, causal=True, label=f"{FN}(2x2x32x16, causal)")


@case("non-multiple sequence lengths S=19, 37, and 50", public=True)
def non_multiple_sequence_lengths(ctx):
    # Catches missing_seq_mask and out-of-bounds tail accesses.
    for seq_len in (19, 37, 50):
        q = torch.from_numpy(ctx.randn(1, 2, seq_len, 16))
        k = torch.from_numpy(ctx.randn(1, 2, seq_len, 16))
        v = torch.from_numpy(ctx.randn(1, 2, seq_len, 16))
        run_wrapper(ctx, q, k, v, causal=False, label=f"{FN}(S={seq_len}, full)")
        run_wrapper(ctx, q, k, v, causal=True, label=f"{FN}(S={seq_len}, causal)")


@case("causal tile skipping: exact lower-triangular K/V tile loads on S=64", public=True)
def causal_tile_skipping_cost(ctx):
    # B=2, H=2, S=64, D=16, BM=16, BN=16:
    # Full attention loads 4 * 4 * 4 = 64 K tiles and 64 V tiles.
    # Strict causal skipping loads 4 * (1 + 2 + 3 + 4) = 40 K tiles and 40 V tiles.
    # Catches no_causal_tile_skipping.
    b, h, s, d = 2, 2, 64, 16
    q = torch.from_numpy(ctx.randn(b, h, s, d))
    k = torch.from_numpy(ctx.randn(b, h, s, d))
    v = torch.from_numpy(ctx.randn(b, h, s, d))
    tracker = tl.TileLoadTracker()
    _, dot_calls = run_wrapper(
        ctx,
        q,
        k,
        v,
        causal=True,
        block_m=16,
        block_n=16,
        label=f"{FN}(2x2x64x16, causal)",
        tracker=tracker,
    )
    k_loads = tracker.loads_for("k_ptr") or tracker.loads_for(k)
    v_loads = tracker.loads_for("v_ptr") or tracker.loads_for(v)
    want_tiles = b * h * 10  # 40 vs 64 full
    check.at_most("k_tile_loads", k_loads, want_tiles, unit="tiles")
    check.at_most("v_tile_loads", v_loads, want_tiles, unit="tiles")
    check.equal(k_loads, want_tiles, label="k_tile_loads")
    check.equal(v_loads, want_tiles, label="v_tile_loads")
    check.equal(dot_calls, 2 * want_tiles, label="tl.dot calls")


# --------------------------------------------------------------------------------------
# Hidden cases
# --------------------------------------------------------------------------------------


@case("high-magnitude scores test online softmax max rescaling across tiles")
def large_scores_online_rescaling(ctx):
    # Catches missing_online_rescale and naive exp overflow across blocks.
    q = torch.from_numpy(ctx.randn(1, 2, 48, 16, scale=4.0))
    k = torch.from_numpy(ctx.randn(1, 2, 48, 16, scale=4.0))
    # Force later key tiles to have much larger scores than tile 0 so m_i jumps sharply.
    k[:, :, 32:, :] *= 3.0
    v = torch.from_numpy(ctx.randn(1, 2, 48, 16))
    run_wrapper(ctx, q, k, v, causal=False, rtol=1e-3, atol=1e-4)
    run_wrapper(ctx, q, k, v, causal=True, rtol=1e-3, atol=1e-4)


@case("rectangular blocks (16x32 and 32x16) and causal tile count")
def rectangular_block_sizes(ctx):
    q = torch.from_numpy(ctx.randn(1, 2, 50, 16))
    k = torch.from_numpy(ctx.randn(1, 2, 50, 16))
    v = torch.from_numpy(ctx.randn(1, 2, 50, 16))
    run_wrapper(ctx, q, k, v, causal=False, block_m=16, block_n=32)
    run_wrapper(ctx, q, k, v, causal=True, block_m=32, block_n=16)

    # Check exact causal tile skipping with asymmetric blocks: S=64, BM=16, BN=32.
    # Query blocks 0..3 have hi = 16, 32, 48, 64 -> ceil(hi / 32) = 1, 1, 2, 2 -> 6 per head.
    q64 = torch.from_numpy(ctx.randn(1, 2, 64, 16))
    k64 = torch.from_numpy(ctx.randn(1, 2, 64, 16))
    v64 = torch.from_numpy(ctx.randn(1, 2, 64, 16))
    tracker = tl.TileLoadTracker()
    run_wrapper(ctx, q64, k64, v64, causal=True, block_m=16, block_n=32, tracker=tracker)
    k_loads = tracker.loads_for("k_ptr") or tracker.loads_for(k64)
    check.equal(k_loads, 2 * 6, label="k_tile_loads (BM=16, BN=32, causal)")


@case("head_dim=32 with default and custom attention scale")
def head_dim_32_and_custom_scale(ctx):
    q = torch.from_numpy(ctx.randn(2, 2, 40, 32))
    k = torch.from_numpy(ctx.randn(2, 2, 40, 32))
    v = torch.from_numpy(ctx.randn(2, 2, 40, 32))
    run_wrapper(ctx, q, k, v, causal=True, scale=None)
    run_wrapper(ctx, q, k, v, causal=False, scale=0.1)


@case("direct kernel launch on read-only inputs and NaN-initialized output")
def direct_kernel_launch(ctx):
    kernel = the_kernel(ctx)
    bh, s, d = 3, 35, 16
    q = np.ascontiguousarray(ctx.randn(bh, s, d))
    k = np.ascontiguousarray(ctx.randn(bh, s, d))
    v = np.ascontiguousarray(ctx.randn(bh, s, d))
    q_c, k_c, v_c = q.copy(), k.copy(), v.copy()
    q.setflags(write=False)
    k.setflags(write=False)
    v.setflags(write=False)
    o = np.full((bh, s, d), np.nan, dtype=np.float32)

    scale = 1.0 / math.sqrt(d)
    grid = (tl.cdiv(s, 16), bh)
    info = tl.launch(
        kernel,
        grid,
        q,
        k,
        v,
        o,
        s * d,
        d,
        1,
        s,
        scale,
        CAUSAL=True,
        BLOCK_M=16,
        BLOCK_N=16,
        HEAD_DIM=d,
    )
    ref = F.scaled_dot_product_attention(
        torch.from_numpy(q_c)[None],
        torch.from_numpy(k_c)[None],
        torch.from_numpy(v_c)[None],
        is_causal=True,
        scale=scale,
    )[0].numpy()
    check.allclose(o, ref, rtol=1e-4, atol=1e-4, label=KERNEL)
    check.equal(info.elements_stored, bh * s * d, label="elements stored")


@case("strided non-contiguous (B, S, H, D).transpose(1, 2) views")
def strided_inputs(ctx):
    q = torch.from_numpy(ctx.randn(2, 24, 3, 16)).transpose(1, 2)
    k = torch.from_numpy(ctx.randn(2, 24, 3, 16)).transpose(1, 2)
    v = torch.from_numpy(ctx.randn(2, 24, 3, 16)).transpose(1, 2)
    run_wrapper(ctx, q, k, v, causal=True)
