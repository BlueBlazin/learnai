"""Tests for nabla-max-relu-where, a lesson of the chain `nabla`."""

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


@case("worked example: amax ties, max(dim) single argmax, relu(0)=0, and maximum ties match PyTorch", public=True)
def worked_example(ctx):
    nb = ctx.solution
    tie_v = [[1.0, 4.0, 4.0], [2.0, 2.0, 2.0]]
    seed_2 = [2.0, 6.0]

    # 1. amax(dim=1) splits ties evenly -> [[0, 1, 1], [2, 2, 2]]. Catches amax_no_tie_division.
    xa = nb.tensor(tie_v, dtype=dd.float64, requires_grad=True)
    ya = xa.amax(dim=1)
    check.that(isinstance(ya.grad_fn, nb.AmaxBackward), "amax must attach AmaxBackward")
    ya.backward(nb.tensor(seed_2, dtype=dd.float64))
    xat = torch.tensor(tie_v, dtype=torch.float64, requires_grad=True)
    xat.amax(dim=1).backward(torch.tensor(seed_2, dtype=torch.float64))
    _assert_grad_close(xa.grad, xat.grad, "worked amax(dim=1) tie grad")

    # 2. max(dim=1) routes all grad to single argmax index -> [[0, 2, 0], [6, 0, 0]]. Catches max_dim_splits_ties.
    xm = nb.tensor(tie_v, dtype=dd.float64, requires_grad=True)
    res = xm.max(dim=1)
    check.that(isinstance(res.values.grad_fn, nb.MaxDimBackward), "max(dim) values must attach MaxDimBackward")
    check.that(res.indices.requires_grad is False, "max(dim) indices must have requires_grad=False")
    res.values.backward(nb.tensor(seed_2, dtype=dd.float64))
    xmt = torch.tensor(tie_v, dtype=torch.float64, requires_grad=True)
    res_t = xmt.max(dim=1)
    res_t.values.backward(torch.tensor(seed_2, dtype=torch.float64))
    _assert_tensor_close(res.values, res_t.values, "worked max(dim=1) values")
    check.equal(res.indices.tolist(), res_t.indices.tolist(), label="worked max(dim=1) indices")
    _assert_grad_close(xm.grad, xmt.grad, "worked max(dim=1) tie grad")

    # 3. relu'(0) == 0 -> [0, 0, 9]. Catches relu_uses_ge_zero.
    xr = nb.tensor([-2.0, 0.0, 3.0], dtype=dd.float64, requires_grad=True)
    yr = nb.relu(xr)
    check.that(isinstance(yr.grad_fn, nb.ReluBackward), "relu must attach ReluBackward")
    yr.backward(nb.tensor([5.0, 7.0, 9.0], dtype=dd.float64))
    xrt = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64, requires_grad=True)
    torch.relu(xrt).backward(torch.tensor([5.0, 7.0, 9.0], dtype=torch.float64))
    _assert_grad_close(xr.grad, xrt.grad, "worked relu at x=0 grad")

    # 4. maximum ties split g/2 -> a=[0, 3, 8], b=[4, 3, 0]. Catches maximum_routes_tie_to_a.
    a = nb.tensor([1.0, 3.0, 5.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([2.0, 3.0, 4.0], dtype=dd.float64, requires_grad=True)
    nb.maximum(a, b).backward(nb.tensor([4.0, 6.0, 8.0], dtype=dd.float64))
    at = torch.tensor([1.0, 3.0, 5.0], dtype=torch.float64, requires_grad=True)
    bt = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
    torch.maximum(at, bt).backward(torch.tensor([4.0, 6.0, 8.0], dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "worked maximum a.grad")
    _assert_grad_close(b.grad, bt.grad, "worked maximum b.grad")


@case("amax, amin, max(), and max(dim) across dims, keepdim, and multi-way ties match PyTorch", public=True)
def amax_and_max_dim_ties_and_keepdim(ctx):
    nb = ctx.solution
    # 3-D (2, 3, 4) with planted 2-way and 3-way ties across different axes.
    # Catches amax_forgets_keepdim_reinsert as well as tie bugs.
    raw = [
        [[3.0, 1.0, 3.0, 2.0], [3.0, 2.0, 1.0, 2.0], [1.0, 2.0, 3.0, 0.0]],
        [[5.0, 5.0, 5.0, 1.0], [2.0, 4.0, 4.0, 3.0], [1.0, 4.0, 2.0, 5.0]],
    ]
    rng = random.Random(202)

    def make_seed(sh):
        if not sh:
            return rng.uniform(0.5, 2.5)
        return [make_seed(sh[1:]) for _ in range(sh[0])]

    for dim, keepdim in [((), False), (1, False), (1, True), (-1, False), ((0, 2), False), ((0, 2), True)]:
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        out = x.amax(dim=dim, keepdim=keepdim)
        out_t = xt.amax(dim=dim, keepdim=keepdim)
        _assert_tensor_close(out, out_t, f"amax(dim={dim}, keepdim={keepdim}) forward")
        seed = make_seed(out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"amax(dim={dim}, keepdim={keepdim}) x.grad")

    # Trap shape (2, 2, 3) for amax(dim=1, keepdim=False) where naive expand gives wrong values.
    trap = [[[2.0, 5.0, 1.0], [2.0, 1.0, 3.0]], [[4.0, 4.0, 4.0], [1.0, 4.0, 2.0]]]
    seed_trap = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]]
    xtr = nb.tensor(trap, dtype=dd.float64, requires_grad=True)
    xtrt = torch.tensor(trap, dtype=torch.float64, requires_grad=True)
    xtr.amax(dim=1, keepdim=False).backward(nb.tensor(seed_trap, dtype=dd.float64))
    xtrt.amax(dim=1, keepdim=False).backward(torch.tensor(seed_trap, dtype=torch.float64))
    _assert_grad_close(xtr.grad, xtrt.grad, "trap (2, 2, 3) amax(dim=1) x.grad")

    # max() with dim=None behaves like amax(), max(dim=None, keepdim=True) raises TypeError,
    # and max(dim) supports both keepdim=False and keepdim=True.
    x0 = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    x0t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    x0.max().backward()
    x0t.max().backward()
    _assert_grad_close(x0.grad, x0t.grad, "max() (dim=None) splits ties")
    check.raises(
        TypeError,
        lambda: x0.max(dim=None, keepdim=True),
        label="max(dim=None, keepdim=True) raises TypeError",
    )

    for dim, keepdim in [(0, False), (1, False), (1, True), (-1, True)]:
        xm = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xmt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        r = xm.max(dim=dim, keepdim=keepdim)
        rt = xmt.max(dim=dim, keepdim=keepdim)
        seed = make_seed(r.values.shape)
        r.values.backward(nb.tensor(seed, dtype=dd.float64))
        rt.values.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_tensor_close(r.values, rt.values, f"max(dim={dim}, keepdim={keepdim}) values")
        check.equal(r.indices.tolist(), rt.indices.tolist(), label=f"max(dim={dim}, keepdim={keepdim}) indices")
        _assert_grad_close(xm.grad, xmt.grad, f"max(dim={dim}, keepdim={keepdim}) x.grad")

    # Given amin, argmax, argmin wrappers.
    xa = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xat = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    xa.amin(dim=1).sum().backward()
    xat.amin(dim=1).sum().backward()
    _assert_grad_close(xa.grad, xat.grad, "amin(dim=1) x.grad")
    check.that(xa.argmax(dim=1).requires_grad is False and xa.argmin(dim=1).requires_grad is False,
               "argmax and argmin must return requires_grad=False tensors")


@case("relu kinks and broadcast maximum/minimum ties match PyTorch", public=True)
def relu_maximum_minimum_kinks_and_broadcast(ctx):
    nb = ctx.solution
    # Broadcast maximum and minimum with ties across (2, 1, 3) and (1, 4, 3).
    a_v = [[[1.0, 0.0, 3.0]], [[-2.0, 2.0, 0.0]]]  # (2, 1, 3)
    b_v = [[[1.0, -1.0, 4.0], [0.0, 0.0, 3.0], [-2.0, 2.0, 1.0], [2.0, 1.0, 0.0]]]  # (1, 4, 3)
    seed_v = [
        [[float(i * 12 + j * 3 + k + 1) * 0.25 for k in range(3)] for j in range(4)]
        for i in range(2)
    ]

    for op_name, fn_n, fn_t in [
        ("maximum", nb.maximum, torch.maximum),
        ("minimum", nb.minimum, torch.minimum),
    ]:
        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
        out = fn_n(a, b)
        out_t = fn_t(at, bt)
        _assert_tensor_close(out, out_t, f"broadcast {op_name} forward")
        out.backward(nb.tensor(seed_v, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
        _assert_grad_close(a.grad, at.grad, f"broadcast {op_name} a.grad")
        _assert_grad_close(b.grad, bt.grad, f"broadcast {op_name} b.grad")

    # maximum rejects non-Tensor second argument with TypeError.
    a0 = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    check.raises(TypeError, lambda: nb.maximum(a0, 1.0), label="maximum with non-Tensor other")

    # relu with multiple zeros, negatives, and positives (method + module function).
    r_v = [[-3.0, 0.0, 2.5, 0.0], [0.0, 1.2, -0.5, 4.0]]
    r_seed = [[1.0, 5.0, -2.0, 8.0], [9.0, 3.0, 4.0, -1.5]]
    r = nb.tensor(r_v, dtype=dd.float64, requires_grad=True)
    rt = torch.tensor(r_v, dtype=torch.float64, requires_grad=True)
    out_r = r.relu()
    out_rt = rt.relu()
    _assert_tensor_close(out_r, out_rt, "relu forward")
    out_r.backward(nb.tensor(r_seed, dtype=dd.float64))
    out_rt.backward(torch.tensor(r_seed, dtype=torch.float64))
    _assert_grad_close(r.grad, rt.grad, "relu grad with zeros")


@case("where, masked_fill, and comparisons (broadcast, scalar, non-grad branch) match PyTorch", public=True)
def where_masked_fill_and_comparisons(ctx):
    nb = ctx.solution
    a_v = [[1.5, -0.5, 2.0], [-1.0, 0.8, 3.0]]  # (2, 3)
    b_v = [0.2, 1.1, -0.4]  # (3,)
    seed_v = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)

    # All six comparisons produce bool tensors with requires_grad=False.
    for op_name, cmp_t in [
        ("==", a == b),
        ("!=", a != b),
        ("<", a < b),
        ("<=", a <= b),
        (">", a > b),
        (">=", a >= b),
    ]:
        check.that(
            cmp_t.dtype is dd.bool and cmp_t.requires_grad is False and cmp_t.grad_fn is None,
            f"comparison '{op_name}' must return bool Tensor with requires_grad=False and grad_fn=None",
        )

    # Broadcast where + masked_fill. Catches where_swaps_branches.
    cond = a > 0.0
    cond_t = at > 0.0
    y = nb.where(cond, a * 2.0, b * 3.0) + a.masked_fill(b < 0.0, -5.0)
    yt = torch.where(cond_t, at * 2.0, bt * 3.0) + at.masked_fill(bt < 0.0, -5.0)
    _assert_tensor_close(y, yt, "broadcast where + masked_fill forward")
    y.backward(nb.tensor(seed_v, dtype=dd.float64))
    yt.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "broadcast where + masked_fill a.grad")
    _assert_grad_close(b.grad, bt.grad, "broadcast where + masked_fill b.grad")

    # where with one scalar branch and where with both scalar branches.
    a2 = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    a2t = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    ws = nb.where(a2 > 0.0, a2, 0.0)
    wst = torch.where(a2t > 0.0, a2t, 0.0)
    ws.backward(nb.tensor(seed_v, dtype=dd.float64))
    wst.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a2.grad, a2t.grad, "where with scalar b grad")

    both_scalars = nb.where(a2 > 0.0, 1.0, -1.0)
    check.that(
        both_scalars.requires_grad is False and both_scalars.grad_fn is None,
        "where(cond, scalar, scalar) must return requires_grad=False and grad_fn=None",
    )

    # One non-grad Tensor branch must leave that branch's .grad as None.
    a3 = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b3_no = nb.tensor(b_v, dtype=dd.float64, requires_grad=False)
    nb.where(a3 > 0.0, a3, b3_no).backward(nb.tensor(seed_v, dtype=dd.float64))
    check.that(b3_no.grad is None, "non-grad branch of where must keep .grad=None")

    # Raw dyad.Tensor boolean condition (not wrapped in nabla.Tensor).
    a_dd = nb.tensor([1.5, -2.5], dtype=dd.float64, requires_grad=True)
    b_dd = nb.tensor([0.5, 3.0], dtype=dd.float64, requires_grad=True)
    at_dd = torch.tensor([1.5, -2.5], dtype=torch.float64, requires_grad=True)
    bt_dd = torch.tensor([0.5, 3.0], dtype=torch.float64, requires_grad=True)
    w_dd = nb.where(dd.tensor([True, False]), a_dd, b_dd)
    wt_dd = torch.where(torch.tensor([True, False]), at_dd, bt_dd)
    _assert_tensor_close(w_dd, wt_dd, "where with raw dyad.Tensor condition forward")
    w_dd.backward(nb.tensor([2.0, -3.0], dtype=dd.float64))
    wt_dd.backward(torch.tensor([2.0, -3.0], dtype=torch.float64))
    _assert_grad_close(a_dd.grad, at_dd.grad, "where with raw dyad.Tensor condition a.grad")
    _assert_grad_close(b_dd.grad, bt_dd.grad, "where with raw dyad.Tensor condition b.grad")


@case("all five backward nodes stay differentiable under _grad_enabled=True and return None for non-grad edges", public=True)
def backward_nodes_differentiable_and_none_edges(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.0, 3.0, 3.0], [2.0, 0.0, -1.0]], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([[2.0, 3.0, 1.0], [2.0, 1.0, -2.0]], dtype=dd.float64, requires_grad=True)
    y_no = nb.tensor([[2.0, 3.0, 1.0], [2.0, 1.0, -2.0]], dtype=dd.float64, requires_grad=False)
    g23 = nb.ones((2, 3), dtype=dd.float64, requires_grad=True)
    g2 = nb.ones((2,), dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # 1. AmaxBackward
        (ga_max,) = x.amax(dim=1).grad_fn.apply(g2)
        check.equal(ga_max.shape, (2, 3), label="AmaxBackward.apply shape")
        check.that(
            ga_max.requires_grad and ga_max.grad_fn is not None,
            "AmaxBackward.apply must stay differentiable under _grad_enabled=True",
        )

        # 2. MaxDimBackward (attaches _ScatterAddBackward only when g.requires_grad is True)
        (gm_dim,) = x.max(dim=1).values.grad_fn.apply(g2)
        check.equal(gm_dim.shape, (2, 3), label="MaxDimBackward.apply shape")
        check.that(
            gm_dim.requires_grad and isinstance(gm_dim.grad_fn, nb._ScatterAddBackward),
            "MaxDimBackward.apply must attach _ScatterAddBackward when _grad_enabled=True and g.requires_grad",
        )
        g2_nograd = nb.ones((2,), dtype=dd.float64, requires_grad=False)
        (gm_dim_ng,) = x.max(dim=1).values.grad_fn.apply(g2_nograd)
        check.that(
            gm_dim_ng.requires_grad is False and gm_dim_ng.grad_fn is None,
            "MaxDimBackward.apply must not attach _ScatterAddBackward when g.requires_grad is False",
        )

        # 3. MaximumBackward (differentiable + None for either non-grad operand)
        gmax_a, gmax_b = nb.maximum(x, y).grad_fn.apply(g23)
        check.that(
            gmax_a.requires_grad and gmax_a.grad_fn is not None
            and gmax_b.requires_grad and gmax_b.grad_fn is not None,
            "MaximumBackward.apply must stay differentiable under _grad_enabled=True",
        )
        gmax_a1, gmax_none = nb.maximum(x, y_no).grad_fn.apply(g23)
        check.that(
            gmax_a1 is not None and gmax_none is None,
            "MaximumBackward.apply must return None for a non-grad right operand",
        )
        gmax_none_a, gmax_b1 = nb.maximum(y_no, x).grad_fn.apply(g23)
        check.that(
            gmax_none_a is None and gmax_b1 is not None and gmax_b1.requires_grad and gmax_b1.grad_fn is not None,
            "MaximumBackward.apply must return None for a non-grad left operand and stay differentiable on right",
        )

        # 4. ReluBackward (catches relu_raw_data_math)
        (gr,) = nb.relu(x).grad_fn.apply(g23)
        check.equal(gr.shape, (2, 3), label="ReluBackward.apply shape")
        check.that(
            gr.requires_grad and gr.grad_fn is not None,
            "ReluBackward.apply must use differentiable nabla ops under _grad_enabled=True",
        )

        # 5. WhereBackward (differentiable + None for non-grad branch; catches where_ignores_non_grad_branch)
        cond = x > 0.0
        gw_a, gw_b = nb.where(cond, x, y).grad_fn.apply(g23)
        check.that(
            gw_a.requires_grad and gw_a.grad_fn is not None
            and gw_b.requires_grad and gw_b.grad_fn is not None,
            "WhereBackward.apply must stay differentiable under _grad_enabled=True",
        )
        gw_a1, gw_none_b = nb.where(cond, x, y_no).grad_fn.apply(g23)
        check.that(
            gw_a1 is not None and gw_none_b is None,
            "WhereBackward.apply must return None for a non-grad b branch",
        )
        gw_none_a, gw_b1 = nb.where(cond, y_no, y).grad_fn.apply(g23)
        check.that(
            gw_none_a is None and gw_b1 is not None and gw_b1.requires_grad,
            "WhereBackward.apply must return None for a non-grad a branch",
        )
    finally:
        nb._grad_enabled = prev


@case("tie-free and kink-free inputs pass both gradcheck and PyTorch across all five ops")
def smooth_inputs_gradcheck(ctx):
    nb = ctx.solution
    # Distinct values well separated from 0 and from each other so finite differences are exact.
    x_v = [[0.7, -1.4, 2.3, 0.4], [-0.9, 1.8, -2.2, 3.1]]  # (2, 4)
    y_v = [[1.5, -0.6, 1.1, -0.8], [0.3, 2.5, -1.2, 0.9]]  # (2, 4)

    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    y = nb.tensor(y_v, dtype=dd.float64, requires_grad=True)

    for name, fn, args in [
        ("amax(dim=1)", lambda u: u.amax(dim=1), x),
        ("max(dim=1)", lambda u: u.max(dim=1).values, x),
        ("maximum", lambda u, v: nb.maximum(u, v), (x, y)),
        ("minimum", lambda u, v: nb.minimum(u, v), (x, y)),
        ("relu", lambda u: nb.relu(u), x),
        ("where", lambda u, v: nb.where(u > 0.1, u * 2.0, v * 3.0), (x, y)),
        ("masked_fill", lambda u: u.masked_fill(u < -0.5, 0.25), x),
    ]:
        check.that(nb.gradcheck(fn, args) is True, f"gradcheck must pass on smooth {name}")


@case("0-D selection ops and non-grad forward paths")
def zero_d_and_non_grad_paths(ctx):
    nb = ctx.solution
    # 0-D scalar amax, max(dim=0), relu, where.
    s = nb.tensor(2.5, dtype=dd.float64, requires_grad=True)
    st = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    y = s.amax() + s.max(dim=0).values + s.relu() + nb.where(s > 0.0, s * 2.0, -s)
    yt = st.amax() + st.max(dim=0).values + st.relu() + torch.where(st > 0.0, st * 2.0, -st)
    _assert_tensor_close(y, yt, "0-D selection chain forward")
    y.backward()
    yt.backward()
    _assert_grad_close(s.grad, st.grad, "0-D selection chain grad")

    # Non-grad inputs must return requires_grad=False and grad_fn=None.
    p = nb.tensor([[1.0, -2.0, 3.0], [4.0, 0.0, -1.0]], dtype=dd.float64, requires_grad=False)
    q = nb.tensor([[0.5, 2.0, 3.0], [1.0, -1.0, 2.0]], dtype=dd.float64, requires_grad=False)
    for name, res in [
        ("amax", p.amax(dim=1)),
        ("max()", p.max()),
        ("max(dim).values", p.max(dim=1).values),
        ("maximum", nb.maximum(p, q)),
        ("relu", nb.relu(p)),
        ("where", nb.where(p > 0.0, p, q)),
    ]:
        check.that(
            res.requires_grad is False and res.grad_fn is None,
            f"{name} on requires_grad=False inputs must return requires_grad=False and grad_fn=None",
        )


@case("float32 precision matches PyTorch 2.15 across amax, max(dim), maximum, relu, and where")
def float32_accuracy(ctx):
    nb = ctx.solution
    a_v = [[1.5, 0.0, -2.0, 3.0], [2.0, 2.0, -0.5, 1.0]]
    b_v = [[1.5, 1.0, -1.0, 2.0], [0.5, 2.0, 0.5, 1.0]]
    a = nb.tensor(a_v, dtype=dd.float32, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float32, requires_grad=True)
    at = torch.tensor(a_v, dtype=torch.float32, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float32, requires_grad=True)

    out = a.amax(dim=1).sum() + a.max(dim=1).values.sum() + nb.maximum(a, b).relu().sum() + nb.where(a > b, a, b).sum()
    out_t = at.amax(dim=1).sum() + at.max(dim=1).values.sum() + torch.maximum(at, bt).relu().sum() + torch.where(at > bt, at, bt).sum()
    _assert_tensor_close(out, out_t, "float32 forward", rtol=1e-5, atol=1e-6)
    out.backward()
    out_t.backward()
    _assert_grad_close(a.grad, at.grad, "float32 a.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(b.grad, bt.grad, "float32 b.grad", rtol=1e-5, atol=1e-6)


@case("seeded random tie-free selection expressions match PyTorch 2.15 and gradcheck")
def seeded_random_selection_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    def rand_apart(sh):
        # Generate values well separated from 0 and from each other so finite differences stay smooth.
        n = 1
        for s in sh:
            n *= s
        vals = [round(rng.uniform(0.3, 2.5) * rng.choice([-1, 1]) + i * 0.13, 4) for i in range(n)]
        rng.shuffle(vals)
        it = iter(vals)

        def build(dims):
            if not dims:
                return next(it)
            return [build(dims[1:]) for _ in range(dims[0])]

        return build(sh)

    for trial, sh in enumerate([(2, 3, 4), (3, 2, 4)]):
        a_v = rand_apart(sh)
        b_v = rand_apart((1, sh[1], sh[2]))
        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)

        def fn_n(u, v):
            return (
                u.amax(dim=-1).sum()
                + u.max(dim=1).values.sum()
                + nb.maximum(u, v).sum()
                + nb.relu(u).sum()
                + nb.where(u > 0.0, u * 1.5, v * 0.5).sum()
            )

        def fn_t(u, v):
            return (
                u.amax(dim=-1).sum()
                + u.max(dim=1).values.sum()
                + torch.maximum(u, v).sum()
                + torch.relu(u).sum()
                + torch.where(u > 0.0, u * 1.5, v * 0.5).sum()
            )

        out = fn_n(a, b)
        out_t = fn_t(at, bt)
        _assert_tensor_close(out, out_t, f"trial {trial} forward")
        out.backward()
        out_t.backward()
        _assert_grad_close(a.grad, at.grad, f"trial {trial} a.grad")
        _assert_grad_close(b.grad, bt.grad, f"trial {trial} b.grad")
        check.that(
            nb.gradcheck(fn_n, (a, b)) is True,
            f"trial {trial}: gradcheck failed on random selection expression",
        )
