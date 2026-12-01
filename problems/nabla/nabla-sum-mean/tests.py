"""Tests for nabla-sum-mean, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_tensor_close(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor on shape and values."""
    check.that(got is not None, f"{label}: expected Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a leaf's nabla.Tensor .grad against a torch.Tensor .grad."""
    check.that(got_grad is not None, f"{label}: expected a Tensor gradient, got None")
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    check.that(
        got_grad.requires_grad is False and got_grad.grad_fn is None,
        f"{label}: leaf .grad must have requires_grad=False and grad_fn=None",
    )
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("worked example: (2, 3, 4) sum and mean along dim=1 match PyTorch and gradcheck", public=True)
def worked_example(ctx):
    nb = ctx.solution
    raw = [
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        [[2.0, 4.0, 6.0, 8.0], [1.0, 3.0, 5.0, 7.0], [0.0, 2.0, 4.0, 6.0]],
    ]
    seed_s = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    seed_m = [[3.0, 6.0, 9.0, 12.0], [15.0, 18.0, 21.0, 24.0]]

    # Part 1: sum(dim=1, keepdim=False)
    xs = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    s = xs.sum(dim=1, keepdim=False)
    check.that(isinstance(s.grad_fn, nb.SumBackward), "sum(dim=1) must attach SumBackward")
    s.backward(nb.tensor(seed_s, dtype=dd.float64))

    xst = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    st = xst.sum(dim=1, keepdim=False)
    st.backward(torch.tensor(seed_s, dtype=torch.float64))
    _assert_tensor_close(s, st, "worked sum(dim=1) forward")
    _assert_grad_close(xs.grad, xst.grad, "worked sum(dim=1) x.grad")

    # Part 2: mean(dim=1, keepdim=False)
    xm = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    m = xm.mean(dim=1, keepdim=False)
    check.that(isinstance(m.grad_fn, nb.MeanBackward), "mean(dim=1) must attach MeanBackward")
    m.backward(nb.tensor(seed_m, dtype=dd.float64))

    xmt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    mt = xmt.mean(dim=1, keepdim=False)
    mt.backward(torch.tensor(seed_m, dtype=torch.float64))
    _assert_tensor_close(m, mt, "worked mean(dim=1) forward")
    _assert_grad_close(xm.grad, xmt.grad, "worked mean(dim=1) x.grad")

    check.that(nb.gradcheck(lambda t: t.sum(dim=1), xs) is True, "gradcheck on sum(dim=1)")
    check.that(nb.gradcheck(lambda t: t.mean(dim=1), xm) is True, "gradcheck on mean(dim=1)")


@case("trap shapes (3, 3) and (2, 2, 3) catch naive right-aligned expand without axis re-insertion", public=True)
def trap_shapes_require_axis_reinsertion(ctx):
    nb = ctx.solution
    # Trap 1: (3, 3) reduced on dim=1 gives (3,); naive expand(3, 3) broadcasts rows instead of columns!
    raw2 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    seed2 = [1.0, 10.0, 100.0]
    for op_name in ("sum", "mean"):
        x = nb.tensor(raw2, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw2, dtype=torch.float64, requires_grad=True)
        out = getattr(x, op_name)(dim=1, keepdim=False)
        out_t = getattr(xt, op_name)(dim=1, keepdim=False)
        out.backward(nb.tensor(seed2, dtype=dd.float64))
        out_t.backward(torch.tensor(seed2, dtype=torch.float64))
        _assert_grad_close(
            x.grad,
            xt.grad,
            f"(3, 3).{op_name}(dim=1, keepdim=False) grad (axis 1 must be re-inserted before expand)",
        )

    # Trap 2: (2, 2, 3) reduced on dim=1 gives (2, 3); naive expand(2, 2, 3) repeats along axis 0!
    raw3 = [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
    ]
    seed3 = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
    for op_name in ("sum", "mean"):
        x = nb.tensor(raw3, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw3, dtype=torch.float64, requires_grad=True)
        out = getattr(x, op_name)(dim=1, keepdim=False)
        out_t = getattr(xt, op_name)(dim=1, keepdim=False)
        out.backward(nb.tensor(seed3, dtype=dd.float64))
        out_t.backward(torch.tensor(seed3, dtype=torch.float64))
        _assert_grad_close(
            x.grad,
            xt.grad,
            f"(2, 2, 3).{op_name}(dim=1, keepdim=False) grad (must re-insert axis 1, not axis 0)",
        )


@case("sum and mean over dim=None, single/negative dim, tuple dims, dim=(), and keepdim match PyTorch", public=True)
def sum_and_mean_dim_variants(ctx):
    nb = ctx.solution
    raw = [
        [[1.0, -2.0, 3.5, 0.5], [0.2, 4.1, -1.3, 2.2], [-0.7, 0.9, 1.4, -2.5]],
        [[2.1, 0.3, -1.1, 1.8], [-3.0, 1.2, 0.4, -0.6], [0.8, -1.5, 2.7, 0.1]],
    ]  # (2, 3, 4)

    variants = [
        (None, False),
        (None, True),
        (0, False),
        (1, False),
        (1, True),
        (-1, False),
        (-2, True),
        ((0, 2), False),
        ((0, 2), True),
        ((-3, -1), False),
        ((), False),
        ((), True),
    ]
    rng = random.Random(101)

    def make_seed(shape):
        if not shape:
            return rng.uniform(0.5, 2.0)
        return [make_seed(shape[1:]) for _ in range(shape[0])]

    for dim, keepdim in variants:
        for op_name in ("sum", "mean"):
            x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
            xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
            out = getattr(x, op_name)(dim=dim, keepdim=keepdim)
            out_t = getattr(xt, op_name)(dim=dim, keepdim=keepdim)
            _assert_tensor_close(out, out_t, f"{op_name}(dim={dim}, keepdim={keepdim}) forward")
            seed_v = make_seed(out.shape)
            out.backward(nb.tensor(seed_v, dtype=dd.float64))
            out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
            _assert_grad_close(x.grad, xt.grad, f"{op_name}(dim={dim}, keepdim={keepdim}) x.grad")

    # Verify gradcheck on multi-axis tuple reduction and mean.
    x_gc = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda t: t.sum(dim=(0, 2)) + t.mean(dim=(0, 2)) * 2.0, x_gc) is True,
        "gradcheck must pass on tuple-dim sum and mean",
    )


@case("_expand_reduced_grad, SumBackward, and MeanBackward stay differentiable under _grad_enabled=True", public=True)
def backward_nodes_differentiable_and_helper(ctx):
    nb = ctx.solution
    raw = [
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        [[-1.0, -2.0, -3.0, -4.0], [2.0, 4.0, 6.0, 8.0], [3.0, 6.0, 9.0, 12.0]],
    ]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    g24 = nb.ones((2, 4), dtype=dd.float64, requires_grad=True)
    g214 = nb.ones((2, 1, 4), dtype=dd.float64, requires_grad=True)
    g3 = nb.ones((3,), dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # Direct helper test: both keepdim=False and keepdim=True.
        e_false = nb._expand_reduced_grad(g3, (2, 3, 4), (0, 2), False)
        check.equal(e_false.shape, (2, 3, 4), label="_expand_reduced_grad keepdim=False shape")
        check.that(
            e_false.requires_grad and e_false.grad_fn is not None,
            "_expand_reduced_grad must stay differentiable under _grad_enabled=True",
        )
        e_true = nb._expand_reduced_grad(g214, (2, 3, 4), (1,), True)
        check.equal(e_true.shape, (2, 3, 4), label="_expand_reduced_grad keepdim=True shape")
        check.that(
            e_true.requires_grad and e_true.grad_fn is not None,
            "_expand_reduced_grad(keepdim=True) must stay differentiable under _grad_enabled=True",
        )

        # SumBackward: catches sum_backward_raw_data_math.
        (gs,) = x.sum(dim=1, keepdim=False).grad_fn.apply(g24)
        check.equal(gs.shape, (2, 3, 4), label="SumBackward.apply shape")
        check.that(
            gs.requires_grad and gs.grad_fn is not None,
            "SumBackward.apply must use differentiable nabla ops under _grad_enabled=True",
        )

        # MeanBackward
        (gm,) = x.mean(dim=1, keepdim=False).grad_fn.apply(g24)
        check.equal(gm.shape, (2, 3, 4), label="MeanBackward.apply shape")
        check.that(
            gm.requires_grad and gm.grad_fn is not None,
            "MeanBackward.apply must use differentiable nabla ops under _grad_enabled=True",
        )
    finally:
        nb._grad_enabled = prev


@case("combined sum + mean expression with broadcast and scalar backward matches PyTorch and gradcheck")
def combined_sum_mean_chain(ctx):
    nb = ctx.solution
    raw = [
        [[1.0, -2.0, 3.5, 0.5], [0.2, 4.1, -1.3, 2.2], [-0.7, 0.9, 1.4, -2.5]],
        [[2.1, 0.3, -1.1, 1.8], [-3.0, 1.2, 0.4, -0.6], [0.8, -1.5, 2.7, 0.1]],
    ]

    def fn(t):
        centered = t - t.mean(dim=-1, keepdim=True)
        return (centered * centered).mean(dim=(0, 2)).sum() + t.sum(dim=1).mean()

    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    out = fn(x)
    out_t = fn(xt)
    _assert_tensor_close(out, out_t, "variance-style combined forward")
    out.backward()
    out_t.backward()
    _assert_grad_close(x.grad, xt.grad, "variance-style combined x.grad")
    check.that(nb.gradcheck(fn, x) is True, "gradcheck must pass on combined sum/mean expression")


@case("0-D reductions, error validation, and non-grad forward paths")
def zero_d_errors_and_non_grad(ctx):
    nb = ctx.solution
    # 0-D scalar sum and mean.
    for dim, keepdim in [(None, False), ((), False), ((), True)]:
        s = nb.tensor(4.5, dtype=dd.float64, requires_grad=True)
        st = torch.tensor(4.5, dtype=torch.float64, requires_grad=True)
        y = s.sum(dim=dim, keepdim=keepdim) + s.mean(dim=dim, keepdim=keepdim) * 3.0
        yt = st.sum(dim=dim, keepdim=keepdim) + st.mean(dim=dim, keepdim=keepdim) * 3.0
        _assert_tensor_close(y, yt, f"0-D sum/mean dim={dim} keepdim={keepdim}")
        y.backward()
        yt.backward()
        _assert_grad_close(s.grad, st.grad, f"0-D grad dim={dim} keepdim={keepdim}")

    # Invalid dim errors.
    x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    check.raises(IndexError, lambda: x.sum(dim=2), label="sum out-of-range dim")
    check.raises(RuntimeError, lambda: x.mean(dim=(0, 0)), label="mean duplicate dim")

    # Non-grad inputs must produce requires_grad=False and grad_fn=None.
    p = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=False)
    for name, res in [
        ("sum()", p.sum()),
        ("sum(dim=1)", p.sum(dim=1)),
        ("mean()", p.mean()),
        ("mean(dim=0, keepdim=True)", p.mean(dim=0, keepdim=True)),
    ]:
        check.that(
            res.requires_grad is False and res.grad_fn is None,
            f"{name} on requires_grad=False tensor must return requires_grad=False and grad_fn=None",
        )


@case("float32 precision matches PyTorch 2.15 for sum and mean")
def float32_accuracy(ctx):
    nb = ctx.solution
    raw = [
        [[1.0, -2.0, 3.5, 0.5], [0.2, 4.1, -1.3, 2.2], [-0.7, 0.9, 1.4, -2.5]],
        [[2.1, 0.3, -1.1, 1.8], [-3.0, 1.2, 0.4, -0.6], [0.8, -1.5, 2.7, 0.1]],
    ]
    x = nb.tensor(raw, dtype=dd.float32, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
    out = x.sum(dim=1) + x.mean(dim=1) * 3.0
    out_t = xt.sum(dim=1) + xt.mean(dim=1) * 3.0
    seed = [[0.5, -1.0, 2.0, 0.25], [-0.75, 1.5, -0.5, 1.25]]
    out.backward(nb.tensor(seed, dtype=dd.float32))
    out_t.backward(torch.tensor(seed, dtype=torch.float32))
    _assert_tensor_close(out, out_t, "float32 forward", rtol=1e-5, atol=1e-6)
    _assert_grad_close(x.grad, xt.grad, "float32 x.grad", rtol=1e-5, atol=1e-6)


@case("seeded random shapes and reduction axes match PyTorch 2.15 and gradcheck")
def seeded_random_reductions_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    def rand_nested(sh):
        if not sh:
            return rng.uniform(-2.0, 2.0)
        return [rand_nested(sh[1:]) for _ in range(sh[0])]

    configs = [
        ((2, 3, 4), 1, False),
        ((2, 3, 4), (0, 2), False),
        ((3, 2, 3), 1, False),
        ((2, 3, 4), (1, 2), True),
        ((2, 2, 3), 0, False),
    ]
    for trial, (sh, dim, keepdim) in enumerate(configs):
        raw = rand_nested(sh)
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

        def fn(t, _d=dim, _k=keepdim):
            return t.sum(dim=_d, keepdim=_k) * 0.7 - t.mean(dim=_d, keepdim=_k) * 1.3

        out = fn(x)
        out_t = fn(xt)
        _assert_tensor_close(out, out_t, f"trial {trial} forward")

        seed = rand_nested(out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"trial {trial} x.grad")
        check.that(
            nb.gradcheck(fn, x) is True,
            f"trial {trial}: gradcheck failed on random sum/mean reduction",
        )
