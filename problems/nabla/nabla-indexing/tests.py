"""Tests for nabla-indexing, a lesson of the chain `nabla`."""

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


def _rand_nested(rng, shape, lo=-1.5, hi=1.5):
    if not shape:
        return round(rng.uniform(lo, hi), 4)
    return [_rand_nested(rng, shape[1:], lo, hi) for _ in range(shape[0])]


@case("worked example: repeated-index embedding lookup, stepped slice, and gather match PyTorch", public=True)
def worked_example(ctx):
    nb = ctx.solution
    e_v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]

    # 1. Repeated integer index [0, 2, 0] accumulates into row 0 (catches index_overwrites_repeats).
    E = nb.tensor(e_v, dtype=dd.float64, requires_grad=True)
    Et = torch.tensor(e_v, dtype=torch.float64, requires_grad=True)
    idx_nb = nb.tensor([0, 2, 0], dtype=dd.int64)
    idx_pt = torch.tensor([0, 2, 0], dtype=torch.long)
    out = E[idx_nb]
    out_t = Et[idx_pt]
    check.that(isinstance(out.grad_fn, nb.IndexBackward), "tensor indexing must attach IndexBackward")
    _assert_tensor_close(out, out_t, "worked repeated index forward")
    g1 = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [4.0, 5.0, 6.0]]
    out.backward(nb.tensor(g1, dtype=dd.float64))
    out_t.backward(torch.tensor(g1, dtype=torch.float64))
    _assert_grad_close(E.grad, Et.grad, "worked repeated index E.grad")

    # 2. Stepped basic slice E[1:4:2, 0:2] zero-pads into (4, 3) (catches slice_returns_grad_unpadded, slice_drops_step, getitem_drops_grad_fn_on_basic_slice).
    E2 = nb.tensor(e_v, dtype=dd.float64, requires_grad=True)
    E2t = torch.tensor(e_v, dtype=torch.float64, requires_grad=True)
    out2 = E2[1:4:2, 0:2]
    out2_t = E2t[1:4:2, 0:2]
    check.that(isinstance(out2.grad_fn, nb.SliceBackward), "basic slicing must attach SliceBackward")
    _assert_tensor_close(out2, out2_t, "worked stepped slice forward")
    g2 = [[2.0, 4.0], [6.0, 8.0]]
    out2.backward(nb.tensor(g2, dtype=dd.float64))
    out2_t.backward(torch.tensor(g2, dtype=torch.float64))
    _assert_grad_close(E2.grad, E2t.grad, "worked stepped slice E.grad")

    # 3. Gather along dim=1 with repeated indices (catches gather_uses_scatter_not_add, gather_hardcodes_dim_zero).
    E3 = nb.tensor(e_v, dtype=dd.float64, requires_grad=True)
    E3t = torch.tensor(e_v, dtype=torch.float64, requires_grad=True)
    gidx_v = [[0, 0], [2, 1], [1, 1], [0, 2]]
    out3 = E3.gather(1, nb.tensor(gidx_v, dtype=dd.int64))
    out3_t = E3t.gather(1, torch.tensor(gidx_v, dtype=torch.long))
    check.that(isinstance(out3.grad_fn, nb.GatherBackward), "gather must attach GatherBackward")
    _assert_tensor_close(out3, out3_t, "worked gather forward")
    g3 = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    out3.backward(nb.tensor(g3, dtype=dd.float64))
    out3_t.backward(torch.tensor(g3, dtype=torch.float64))
    _assert_grad_close(E3.grad, E3t.grad, "worked gather E.grad")


@case("basic indexing: ints, negative indices, stepped slices, None, ..., and non-contiguous inputs", public=True)
def basic_slicing_and_non_contiguous(ctx):
    nb = ctx.solution
    rng = random.Random(110)
    raw = _rand_nested(rng, (3, 4, 5))

    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    # Combine int, negative index, stepped slice, None (newaxis), Ellipsis, and non-contiguous permute.
    y1 = x[0:3:2, -1, 1:5:2]
    y2 = x[-2, None, 1:4, ...]
    y3 = x[..., 2]
    xp = x.permute(2, 0, 1)  # (5, 3, 4), non-contiguous
    y4 = xp[1:5:2, 1:, None, -2]

    y1t = xt[0:3:2, -1, 1:5:2]
    y2t = xt[-2, None, 1:4, ...]
    y3t = xt[..., 2]
    xpt = xt.permute(2, 0, 1)
    y4t = xpt[1:5:2, 1:, None, -2]

    for lbl, r, rt in [("stepped+neg", y1, y1t), ("None+...", y2, y2t), ("ellipsis", y3, y3t), ("noncontig", y4, y4t)]:
        check.that(isinstance(r.grad_fn, nb.SliceBackward), f"{lbl}: must attach SliceBackward")
        _assert_tensor_close(r, rt, f"basic {lbl} forward")

    loss = (y1 * 1.5).sum() + (y2 * -2.0).sum() + (y3 * 0.7).sum() + (y4 * 3.0).sum()
    losst = (y1t * 1.5).sum() + (y2t * -2.0).sum() + (y3t * 0.7).sum() + (y4t * 3.0).sum()
    loss.backward()
    losst.backward()
    _assert_grad_close(x.grad, xt.grad, "basic indexing combined x.grad")

    # gradcheck on a smaller 3-D tensor with None, ..., negative index, and stepped slice.
    xs = nb.tensor(_rand_nested(rng, (2, 3, 4)), dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda t: t[0:2, None, -1, 0:4:2].sum() + t[..., 1].sum(), xs) is True,
        "gradcheck failed on basic indexing with None, ..., negative index, and step",
    )


@case("advanced indexing: repeated 2-D indices, bool mask, multi-tensor broadcast, mixed slice, and index_select", public=True)
def advanced_indexing_and_index_select(ctx):
    nb = ctx.solution
    rng = random.Random(220)
    raw = _rand_nested(rng, (5, 4))

    # 1. 2-D integer tensor with heavy repetition (embedding batch).
    E = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    Et = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    idx2 = [[0, 2, 0], [2, 4, 0]]
    w2 = _rand_nested(rng, (2, 3, 4))
    out = E[nb.tensor(idx2, dtype=dd.int64)]
    out_t = Et[torch.tensor(idx2, dtype=torch.long)]
    _assert_tensor_close(out, out_t, "2-D repeated index forward")
    out.backward(nb.tensor(w2, dtype=dd.float64))
    out_t.backward(torch.tensor(w2, dtype=torch.float64))
    _assert_grad_close(E.grad, Et.grad, "2-D repeated index E.grad")

    # 2. Bool mask indexing.
    b = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    bt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    mask = b > 0.0
    mask_t = bt > 0.0
    bm = b[mask]
    check.that(isinstance(bm.grad_fn, nb.IndexBackward), "bool mask indexing must attach IndexBackward")
    (bm ** 2).sum().backward()
    (bt[mask_t] ** 2).sum().backward()
    _assert_grad_close(b.grad, bt.grad, "bool mask b.grad")

    # 3. Multi-tensor broadcast indexing with repeated pairs: (2, 1) and (3,) -> (2, 3).
    m = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    mt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    r_idx = [[0], [0]]
    c_idx = [1, 3, 1]
    w_bc = _rand_nested(rng, (2, 3))
    out_m = m[nb.tensor(r_idx, dtype=dd.int64), nb.tensor(c_idx, dtype=dd.int64)]
    out_mt = mt[torch.tensor(r_idx, dtype=torch.long), torch.tensor(c_idx, dtype=torch.long)]
    _assert_tensor_close(out_m, out_mt, "multi-tensor broadcast forward")
    out_m.backward(nb.tensor(w_bc, dtype=dd.float64))
    out_mt.backward(torch.tensor(w_bc, dtype=torch.float64))
    _assert_grad_close(m.grad, mt.grad, "multi-tensor broadcast m.grad")

    # 4. Mixed slice + repeated tensor index.
    mx = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    mxt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    col_nb = nb.tensor([1, 1, 3], dtype=dd.int64)
    col_pt = torch.tensor([1, 1, 3], dtype=torch.long)
    (mx[1:4, col_nb] * 2.5).sum().backward()
    (mxt[1:4, col_pt] * 2.5).sum().backward()
    _assert_grad_close(mx.grad, mxt.grad, "mixed slice + tensor index mx.grad")

    # 5. Python list indexing with repeated indices (E[[0, 2, 0]]).
    pl = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    plt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    w_pl = _rand_nested(rng, (3, 4))
    out_pl = pl[[0, 2, 0]]
    out_plt = plt[[0, 2, 0]]
    check.that(isinstance(out_pl.grad_fn, nb.IndexBackward), "Python list indexing must attach IndexBackward")
    _assert_tensor_close(out_pl, out_plt, "Python list index forward")
    out_pl.backward(nb.tensor(w_pl, dtype=dd.float64))
    out_plt.backward(torch.tensor(w_pl, dtype=torch.float64))
    _assert_grad_close(pl.grad, plt.grad, "Python list index pl.grad")

    # 6. Given index_select with repeated indices along dim=0 and dim=-1.
    s = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    st = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    sel0 = s.index_select(0, nb.tensor([0, 3, 0], dtype=dd.int64))
    sel1 = s.index_select(-1, nb.tensor([2, 2, 0], dtype=dd.int64))
    sel0t = st.index_select(0, torch.tensor([0, 3, 0], dtype=torch.long))
    sel1t = st.index_select(-1, torch.tensor([2, 2, 0], dtype=torch.long))
    (sel0 * 1.5).sum().backward()
    (sel1 * -0.5).sum().backward()
    (sel0t * 1.5).sum().backward()
    (sel1t * -0.5).sum().backward()
    _assert_grad_close(s.grad, st.grad, "index_select repeated s.grad")


@case("gather along dim 0, 1, 2, and negative dim with repeated indices matches PyTorch and gradcheck", public=True)
def gather_all_dims_and_repeats(ctx):
    nb = ctx.solution
    rng = random.Random(330)
    raw = _rand_nested(rng, (2, 3, 4))

    cases = [
        (0, [[[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]], [[0, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 0]]]),
        (1, [[[0, 2, 1, 0], [0, 2, 2, 1]], [[1, 1, 0, 2], [2, 0, 1, 2]]]),
        (2, [[[0, 0, 3], [2, 1, 2], [3, 3, 1]], [[1, 0, 1], [2, 2, 2], [0, 3, 0]]]),
        (-1, [[[3, 3], [0, 1], [2, 2]], [[1, 1], [3, 0], [0, 0]]]),
    ]
    for dim, idx_v in cases:
        x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        idx_nb = nb.tensor(idx_v, dtype=dd.int64)
        idx_pt = torch.tensor(idx_v, dtype=torch.long)
        out = x.gather(dim, idx_nb)
        out_t = xt.gather(dim, idx_pt)
        _assert_tensor_close(out, out_t, f"gather(dim={dim}) forward")
        seed = _rand_nested(rng, out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"gather(dim={dim}) x.grad")

    # Also accept a raw dd.Tensor index directly in gather, and verify gradcheck on dim=-1.
    xs = nb.tensor(_rand_nested(rng, (2, 3, 4)), dtype=dd.float64, requires_grad=True)
    raw_idx = dd.tensor([[[3, 3], [0, 1], [2, 2]], [[1, 1], [3, 0], [0, 0]]], dtype=dd.int64)
    check.that(
        nb.gradcheck(lambda t: t.gather(-1, raw_idx), xs) is True,
        "gradcheck failed on gather(dim=-1) with repeated indices",
    )


@case("SliceBackward, IndexBackward, and GatherBackward preserve second-order grad_fn under _grad_enabled=True", public=True)
def backward_nodes_second_order_contract(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=dd.float64, requires_grad=True)
    y_sl = x[1:4:2, 0:2]
    y_ix = x[nb.tensor([0, 2, 0], dtype=dd.int64)]
    y_ga = x.gather(1, nb.tensor([[0, 0], [2, 1], [1, 1], [0, 2]], dtype=dd.int64))

    for name, y in [("SliceBackward", y_sl), ("IndexBackward", y_ix), ("GatherBackward", y_ga)]:
        check.equal(
            y.grad_fn.saved_tensors,
            (),
            label=f"{name}.saved_tensors must be empty (do not retain input tensor)",
        )

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        for name, y, expected_cls in [
            ("SliceBackward", y_sl, nb._IndexScatterBackward),
            ("IndexBackward", y_ix, nb._IndexScatterBackward),
            ("GatherBackward", y_ga, nb._ScatterAddBackward),
        ]:
            # When grad.requires_grad=True, must attach the second-order node (catches index/gather_drops_second_order_grad_fn).
            g_req = nb.ones(y.shape, dtype=dd.float64, requires_grad=True)
            (gx,) = y.grad_fn.apply(g_req)
            check.equal(gx.shape, x.shape, label=f"{name}.apply shape")
            check.that(
                gx.requires_grad and isinstance(gx.grad_fn, expected_cls),
                f"{name}.apply must attach {expected_cls.__name__} when _grad_enabled=True and grad.requires_grad=True",
            )
            # Applying the attached second-order node must map back to y.shape.
            (gg,) = gx.grad_fn.apply(nb.ones(x.shape, dtype=dd.float64, requires_grad=True))
            check.equal(gg.shape, y.shape, label=f"{expected_cls.__name__}.apply shape")

            # When grad.requires_grad=False, must NOT attach a grad_fn (catches gather_attaches_grad_fn_for_nograd_g).
            g_no = nb.ones(y.shape, dtype=dd.float64, requires_grad=False)
            (gx_no,) = y.grad_fn.apply(g_no)
            check.that(
                gx_no.requires_grad is False and gx_no.grad_fn is None,
                f"{name}.apply must return requires_grad=False and grad_fn=None when grad.requires_grad is False",
            )

        # When _grad_enabled=False, apply(g_req) must NOT attach a second-order grad_fn.
        nb._grad_enabled = False
        for name, y in [("SliceBackward", y_sl), ("IndexBackward", y_ix), ("GatherBackward", y_ga)]:
            g_req = nb.ones(y.shape, dtype=dd.float64, requires_grad=True)
            (gx_dis,) = y.grad_fn.apply(g_req)
            check.that(
                gx_dis.requires_grad is False and gx_dis.grad_fn is None,
                f"{name}.apply must return requires_grad=False and grad_fn=None when _grad_enabled is False",
            )
    finally:
        nb._grad_enabled = prev


@case("non-grad inputs and _grad_enabled=False return non-differentiable outputs")
def non_grad_inputs(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=dd.float64, requires_grad=False)
    for name, out in [
        ("basic slice", x[0:2, 1:]),
        ("integer index", x[nb.tensor([0, 2, 0], dtype=dd.int64)]),
        ("list index", x[[0, 2, 0]]),
        ("bool mask", x[x > 3.0]),
        ("gather", x.gather(1, nb.tensor([[0, 0], [1, 2], [2, 0]], dtype=dd.int64))),
        ("index_select", x.index_select(0, nb.tensor([1, 1], dtype=dd.int64))),
    ]:
        check.that(
            out.requires_grad is False and out.grad_fn is None,
            f"{name} on requires_grad=False tensor must return requires_grad=False and grad_fn=None",
        )

    xg = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=dd.float64, requires_grad=True)
    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        for name, out in [
            ("basic slice", xg[0:2, 1:]),
            ("integer index", xg[nb.tensor([0, 2, 0], dtype=dd.int64)]),
            ("list index", xg[[0, 2, 0]]),
            ("bool mask", xg[xg > 3.0]),
            ("gather", xg.gather(1, nb.tensor([[0, 0], [1, 2], [2, 0]], dtype=dd.int64))),
        ]:
            check.that(
                out.requires_grad is False and out.grad_fn is None,
                f"{name} with _grad_enabled=False must return requires_grad=False and grad_fn=None",
            )
    finally:
        nb._grad_enabled = prev


@case("float32 precision matches PyTorch 2.15 across slicing, repeated indexing, and gather")
def float32_accuracy(ctx):
    nb = ctx.solution
    rng = random.Random(440)
    raw = _rand_nested(rng, (4, 3))
    x = nb.tensor(raw, dtype=dd.float32, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float32, requires_grad=True)

    idx_nb = nb.tensor([0, 3, 0, 2], dtype=dd.int64)
    idx_pt = torch.tensor([0, 3, 0, 2], dtype=torch.long)
    gidx_nb = nb.tensor([[0, 0], [1, 2], [2, 2], [0, 1]], dtype=dd.int64)
    gidx_pt = torch.tensor([[0, 0], [1, 2], [2, 2], [0, 1]], dtype=torch.long)

    out = x[1:4:2, 0:2].sum() + (x[idx_nb] * 1.5).sum() + (x.gather(1, gidx_nb) * -0.5).sum()
    out_t = xt[1:4:2, 0:2].sum() + (xt[idx_pt] * 1.5).sum() + (xt.gather(1, gidx_pt) * -0.5).sum()
    _assert_tensor_close(out, out_t, "float32 indexing forward", rtol=1e-5, atol=1e-6)
    out.backward()
    out_t.backward()
    _assert_grad_close(x.grad, xt.grad, "float32 indexing x.grad", rtol=1e-5, atol=1e-6)


@case("seeded random repeated indexing and gather pass PyTorch 2.15 and gradcheck")
def seeded_random_indexing_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    raw = _rand_nested(rng, (4, 3))
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    # Plant guaranteed duplicates in both row lookup and gather along dim=1.
    row_ids = [rng.randrange(4) for _ in range(5)]
    row_ids[0] = row_ids[2]
    g_ids = [[rng.randrange(3) for _ in range(2)] for _ in range(4)]
    g_ids[0][1] = g_ids[0][0]

    r_nb = nb.tensor(row_ids, dtype=dd.int64)
    r_pt = torch.tensor(row_ids, dtype=torch.long)
    g_nb = nb.tensor(g_ids, dtype=dd.int64)
    g_pt = torch.tensor(g_ids, dtype=torch.long)

    def fn_n(u):
        return (u[r_nb] * 1.2).sum() + (u.gather(1, g_nb) * -0.7).sum() + (u[0:4:2, 1:] * 0.5).sum()

    def fn_t(u):
        return (u[r_pt] * 1.2).sum() + (u.gather(1, g_pt) * -0.7).sum() + (u[0:4:2, 1:] * 0.5).sum()

    out = fn_n(x)
    out_t = fn_t(xt)
    _assert_tensor_close(out, out_t, "random indexing forward")
    out.backward()
    out_t.backward()
    _assert_grad_close(x.grad, xt.grad, "random indexing x.grad")
    check.that(nb.gradcheck(fn_n, x) is True, "gradcheck failed on random repeated indexing + gather")
