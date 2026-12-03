"""Tests for triton-fused-cross-entropy.

Verifies numerical parity of loss, d_hidden, and d_weight against PyTorch autograd
with ignore_index and extreme logits, checks in-place dX_c overwrite in
`cross_entropy_fwd_bwd_kernel`, and proves peak materialized tensor elements stay
O(chunk_size * V) rather than O(N * V).
"""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from learnai.judge import case, check
from learnai.kit import tritonshim as tl

KERNEL = "cross_entropy_fwd_bwd_kernel"
FN = "fused_linear_cross_entropy"


def the_kernel(ctx):
    kernel = getattr(ctx.solution, KERNEL)
    check.that(
        isinstance(kernel, tl.JITFunction),
        f"{KERNEL}: is not a kernel; decorate the function with @tl.jit",
    )
    return kernel


class MaxTensorWatcher(TorchDispatchMode):
    """Tracks the largest PyTorch tensor materialized during a call."""

    def __init__(self) -> None:
        self.max_numel = 0
        self.largest_shape: tuple[int, ...] = ()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))

        def visit(obj):
            if isinstance(obj, torch.Tensor):
                n = int(obj.numel())
                if n > self.max_numel:
                    self.max_numel = n
                    self.largest_shape = tuple(obj.shape)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    visit(item)

        visit(out)
        return out


@contextmanager
def spy_launches(target_kernel):
    """Track every tl.launch call targeting `target_kernel`."""
    orig_launch = tl.launch
    records = []

    def wrapped(kernel, grid, *args, **kwargs):
        if kernel is target_kernel:
            max_arg_numel = 0
            for a in (*args, *kwargs.values()):
                if isinstance(a, torch.Tensor):
                    max_arg_numel = max(max_arg_numel, int(a.numel()))
                elif isinstance(a, np.ndarray):
                    max_arg_numel = max(max_arg_numel, int(a.size))
            records.append({"grid": grid, "max_arg_numel": max_arg_numel})
        return orig_launch(kernel, grid, *args, **kwargs)

    tl.launch = wrapped
    try:
        yield records
    finally:
        tl.launch = orig_launch


def ref_autograd(
    hidden: np.ndarray,
    weight: np.ndarray,
    targets: np.ndarray,
    ignore_index: int = -100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if int((targets != ignore_index).sum()) == 0:
        return (
            np.array(0.0, dtype=np.float32),
            np.zeros_like(hidden, dtype=np.float32),
            np.zeros_like(weight, dtype=np.float32),
        )
    h = torch.tensor(hidden, dtype=torch.float32, requires_grad=True)
    w = torch.tensor(weight, dtype=torch.float32, requires_grad=True)
    t = torch.tensor(targets, dtype=torch.int64)
    loss = F.cross_entropy(h @ w.T, t, ignore_index=ignore_index, reduction="mean")
    loss.backward()
    return (
        loss.detach().numpy().astype(np.float32),
        h.grad.detach().numpy().astype(np.float32),
        w.grad.detach().numpy().astype(np.float32),
    )


def run_wrapper(
    ctx,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 32,
    ignore_index: int = -100,
    block_v: int = 64,
    label: str = FN,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    watcher: MaxTensorWatcher | None = None,
    tracker: tl.TileLoadTracker | None = None,
):
    kernel = the_kernel(ctx)
    h_orig = hidden.clone()
    w_orig = weight.clone()
    t_orig = targets.clone()
    n_valid = int((t_orig != ignore_index).sum().item())

    with spy_launches(kernel) as launches:
        if watcher is not None and tracker is not None:
            with watcher, tracker:
                res = ctx.solution.fused_linear_cross_entropy(
                    hidden,
                    weight,
                    targets,
                    chunk_size=chunk_size,
                    ignore_index=ignore_index,
                    block_v=block_v,
                )
        else:
            res = ctx.solution.fused_linear_cross_entropy(
                hidden,
                weight,
                targets,
                chunk_size=chunk_size,
                ignore_index=ignore_index,
                block_v=block_v,
            )

    check.that(
        isinstance(res, tuple) and len(res) == 3,
        f"{label}: expected a 3-tuple (loss, d_hidden, d_weight)",
    )
    loss, d_hidden, d_weight = res
    for name, val, want_shape in (
        ("loss", loss, ()),
        ("d_hidden", d_hidden, tuple(h_orig.shape)),
        ("d_weight", d_weight, tuple(w_orig.shape)),
    ):
        check.that(isinstance(val, torch.Tensor), f"{label}.{name}: expected a torch.Tensor")
        check.that(
            tuple(val.shape) == want_shape,
            f"{label}.{name}: got shape {tuple(val.shape)}, expected shape {want_shape}",
        )
        check.that(
            val.dtype == torch.float32,
            f"{label}.{name}: got dtype {val.dtype}, expected float32",
        )
    check.that(bool(torch.equal(hidden, h_orig)), f"{label}: hidden was modified in place")
    check.that(bool(torch.equal(weight, w_orig)), f"{label}: weight was modified in place")
    check.that(bool(torch.equal(targets, t_orig)), f"{label}: targets was modified in place")

    want_loss, want_dh, want_dw = ref_autograd(
        h_orig.numpy(), w_orig.numpy(), t_orig.numpy(), ignore_index=ignore_index
    )
    check.allclose(loss.detach().numpy(), want_loss, rtol=rtol, atol=atol, label=f"{label}.loss")
    check.allclose(
        d_hidden.detach().numpy(), want_dh, rtol=rtol, atol=atol, label=f"{label}.d_hidden"
    )
    check.allclose(
        d_weight.detach().numpy(), want_dw, rtol=rtol, atol=atol, label=f"{label}.d_weight"
    )
    if n_valid > 0:
        check.that(
            len(launches) >= 1,
            f"{label}: {KERNEL} was not launched; the cross-entropy must run in the Triton kernel",
        )
    return (loss, d_hidden, d_weight), launches


# --------------------------------------------------------------------------------------
# Public cases
# --------------------------------------------------------------------------------------


@case("worked example: 3 tokens, 4 classes, chunk_size=2, one ignored token", public=True)
def worked_example(ctx):
    hidden = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    weight = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32
    )
    targets = torch.tensor([1, -100, 3], dtype=torch.int64)
    (loss, d_hidden, _), launches = run_wrapper(
        ctx,
        hidden,
        weight,
        targets,
        chunk_size=2,
        ignore_index=-100,
        block_v=2,
        label=f"{FN}(worked example)",
    )
    check.allclose(float(loss.item()), 0.816466, rtol=1e-4, atol=1e-5, label="worked loss")
    check.allclose(
        d_hidden.numpy(),
        np.array([[-0.134471, 0.25], [0.0, 0.0], [-0.134471, -0.134471]], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="worked d_hidden",
    )
    check.that(
        len(launches) == 2,
        f"worked example: expected 2 chunk launches for N=3, chunk_size=2, got {len(launches)}",
    )


@case("non-multiple chunk size and vocabulary size with ignored tokens", public=True)
def non_multiple_chunks_and_vocab(ctx):
    # N=19 not divisible by chunk_size=6; V=37 not divisible by block_v=16.
    h = torch.from_numpy(ctx.randn(19, 8))
    w = torch.from_numpy(ctx.randn(37, 8))
    t = torch.from_numpy(ctx.randint(0, 37, (19,)))
    t[2] = -100
    t[7] = -100
    t[18] = -100
    run_wrapper(ctx, h, w, t, chunk_size=6, ignore_index=-100, block_v=16)


@case("all targets ignored returns zero loss and zero gradients", public=True)
def all_ignored_zero_grad(ctx):
    # Catches forgets_zero_valid_guard (0/0 NaN).
    h = torch.from_numpy(ctx.randn(12, 8))
    w = torch.from_numpy(ctx.randn(24, 8))
    t = torch.full((12,), -100, dtype=torch.int64)
    run_wrapper(ctx, h, w, t, chunk_size=4, ignore_index=-100, block_v=16)
    t_custom = torch.full((12,), -1, dtype=torch.int64)
    run_wrapper(ctx, h, w, t_custom, chunk_size=4, ignore_index=-1, block_v=16)


@case("peak materialized logits stay O(C * V) rather than O(N * V)", public=True)
def chunked_peak_memory_cost(ctx):
    # N=96, D=16, V=96, chunk_size=24 -> N*V=9216 vs C*V=2304 (4x reduction).
    # Catches materializes_full_logits.
    n, d, v, c = 96, 16, 96, 24
    h = torch.from_numpy(ctx.randn(n, d))
    w = torch.from_numpy(ctx.randn(v, d))
    t = torch.from_numpy(ctx.randint(0, v, (n,)))
    t[::7] = -100

    watcher = MaxTensorWatcher()
    tracker = tl.TileLoadTracker()
    _, launches = run_wrapper(
        ctx,
        h,
        w,
        t,
        chunk_size=c,
        ignore_index=-100,
        block_v=32,
        label=f"{FN}(N=96, D=16, V=96, C=24)",
        watcher=watcher,
        tracker=tracker,
    )

    limit_elems = c * v
    check.at_most("peak_tensor_elements", watcher.max_numel, limit_elems, unit="elems")
    check.that(
        len(launches) >= tl.cdiv(n, c),
        f"chunk_launches: ran {len(launches)} kernel launches, expected at least {tl.cdiv(n, c)}",
    )
    max_arg = max(rec["max_arg_numel"] for rec in launches)
    check.at_most("kernel_logits_elements", max_arg, limit_elems, unit="elems")
    max_off = max((e.max_offset for e in tracker.events), default=0)
    check.that(
        max_off < limit_elems,
        f"kernel load offset {max_off} reached >= {limit_elems} (C * V); logits must be chunked",
    )
    logits_param = next(iter(the_kernel(ctx).signature.parameters))
    n_valid = int((t != -100).sum().item())
    max_logits_loads = n_valid * (2 * tl.cdiv(v, 32) + 1)
    logits_loads = tracker.loads_for(logits_param)
    check.at_most("logits_tile_loads", logits_loads, max_logits_loads, unit="loads")


# --------------------------------------------------------------------------------------
# Hidden cases
# --------------------------------------------------------------------------------------


@case("extreme logits up to +/-500 require online max stabilization")
def extreme_logits_stability(ctx):
    # Catches naive_exp_no_online_max (exp(500) overflows float32 to inf/NaN).
    h = torch.from_numpy(ctx.randn(10, 8, scale=15.0))
    w = torch.from_numpy(ctx.randn(40, 8, scale=10.0))
    t = torch.from_numpy(ctx.randint(0, 40, (10,)))
    t[3] = -100
    run_wrapper(ctx, h, w, t, chunk_size=4, ignore_index=-100, block_v=16, rtol=1e-3, atol=1e-3)


@case("direct kernel launch overwrites logits in place with scaled dX_c")
def direct_kernel_inplace_check(ctx):
    # Catches ignores_ignore_index_grad and divides_by_n_not_n_valid directly in the kernel.
    kernel = the_kernel(ctx)
    c, v = 5, 37
    logits = np.ascontiguousarray(ctx.randn(c, v, scale=2.0))
    targets = np.ascontiguousarray(ctx.randint(0, v, (c,)))
    targets[2] = -100
    n_valid = 4
    losses = np.full((c,), np.nan, dtype=np.float32)

    # Expected per-token NLL and in-place dX_c.
    x64 = logits.astype(np.float64)
    x_max = x64.max(axis=1, keepdims=True)
    lse = x_max[:, 0] + np.log(np.exp(x64 - x_max).sum(axis=1))
    probs = np.exp(x64 - lse[:, None])
    want_losses = np.zeros(c, dtype=np.float32)
    want_dx = np.zeros((c, v), dtype=np.float32)
    for r in range(c):
        if targets[r] != -100:
            want_losses[r] = float(lse[r] - x64[r, targets[r]])
            row_grad = probs[r].copy()
            row_grad[targets[r]] -= 1.0
            want_dx[r] = (row_grad / n_valid).astype(np.float32)

    with tl.TileLoadTracker() as tracker:
        tl.launch(kernel, (c,), logits, targets, losses, v, v, n_valid, -100, BLOCK_V=16)
    check.allclose(losses, want_losses, rtol=1e-4, atol=1e-4, label=f"{KERNEL}.losses")
    check.allclose(logits, want_dx, rtol=1e-4, atol=1e-4, label=f"{KERNEL}.in_place_dX")
    max_logits_loads = n_valid * (2 * tl.cdiv(v, 16) + 1)
    check.at_most("direct_logits_loads", tracker.loads_for(logits), max_logits_loads, unit="loads")


@case("custom ignore_index=0 with 80% ignored tokens and an all-ignored chunk")
def custom_ignore_index_and_high_ignore_ratio(ctx):
    # Catches divides_by_n_not_n_valid and hardcoded -100.
    h = torch.from_numpy(ctx.randn(20, 8))
    w = torch.from_numpy(ctx.randn(30, 8))
    t = torch.zeros(20, dtype=torch.int64)
    # Chunk 0 (0..7) is entirely ignored; only 4 tokens in chunks 1 and 2 are valid.
    t[9] = 5
    t[12] = 17
    t[15] = 29
    t[19] = 1
    run_wrapper(ctx, h, w, t, chunk_size=8, ignore_index=0, block_v=16)


@case("single token with vocab smaller than block_v and single-chunk input")
def single_chunk_and_tiny_vocab(ctx):
    h1 = torch.from_numpy(ctx.randn(1, 4))
    w1 = torch.from_numpy(ctx.randn(3, 4))
    t1 = torch.tensor([2], dtype=torch.int64)
    run_wrapper(ctx, h1, w1, t1, chunk_size=8, ignore_index=-100, block_v=16)

    h2 = torch.from_numpy(ctx.randn(16, 4))
    w2 = torch.from_numpy(ctx.randn(64, 4))
    t2 = torch.from_numpy(ctx.randint(0, 64, (16,)))
    run_wrapper(ctx, h2, w2, t2, chunk_size=16, ignore_index=-100, block_v=16)


@case("strided non-contiguous input views")
def strided_inputs(ctx):
    h_big = torch.from_numpy(ctx.randn(24, 16))
    w_big = torch.from_numpy(ctx.randn(50, 8))
    t_big = torch.from_numpy(ctx.randint(0, 25, (24,)))
    t_big[4] = -100
    run_wrapper(
        ctx,
        h_big[::2, ::2],
        w_big[::2],
        t_big[::2],
        chunk_size=5,
        ignore_index=-100,
        block_v=16,
    )
