"""Tests for nabla-shape-ops, a lesson of the chain `nabla`."""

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


@case("worked example: 3-D cyclic permute(2, 0, 1) and expand(2, 3, 2) match PyTorch and gradcheck", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # Part 1: 3-D cyclic permute (1, 2, 3) -> (3, 1, 2) with inverse (1, 2, 0).
    x_v = [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]
    seed_p = [[[10.0, 20.0]], [[30.0, 40.0]], [[50.0, 60.0]]]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    p = x.permute(2, 0, 1)
    check.that(
        isinstance(p.grad_fn, nb.PermuteBackward),
        "permute(2, 0, 1) must attach PermuteBackward",
    )
    p.backward(nb.tensor(seed_p, dtype=dd.float64))

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    pt = xt.permute(2, 0, 1)
    pt.backward(torch.tensor(seed_p, dtype=torch.float64))
    _assert_tensor_close(p, pt, "permute(2, 0, 1) forward")
    _assert_grad_close(x.grad, xt.grad, "permute(2, 0, 1) x.grad")
    check.that(
        nb.gradcheck(lambda t: t.permute(2, 0, 1), x) is True,
        "gradcheck must pass on 3-D cyclic permute(2, 0, 1)",
    )

    # Part 2: expand (3, 1) -> (2, 3, 2) and sum_to_size backward.
    v_v = [[1.0], [2.0], [3.0]]
    seed_e = [
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        [[2.0, 1.0], [4.0, 3.0], [6.0, 5.0]],
    ]
    v = nb.tensor(v_v, dtype=dd.float64, requires_grad=True)
    e = v.expand(2, 3, 2)
    check.that(
        isinstance(e.grad_fn, nb.ExpandBackward),
        "expand(2, 3, 2) must attach ExpandBackward",
    )
    e.backward(nb.tensor(seed_e, dtype=dd.float64))

    vt = torch.tensor(v_v, dtype=torch.float64, requires_grad=True)
    et = vt.expand(2, 3, 2)
    et.backward(torch.tensor(seed_e, dtype=torch.float64))
    _assert_tensor_close(e, et, "expand(2, 3, 2) forward")
    _assert_grad_close(v.grad, vt.grad, "expand(2, 3, 2) v.grad")
    check.that(
        nb.gradcheck(lambda t: t.expand(2, 3, 2), v) is True,
        "gradcheck must pass on expand(2, 3, 2)",
    )


@case("non-involution 3-D/4-D permute, transpose, T, and mT match PyTorch and gradcheck", public=True)
def cyclic_permute_and_transpose(ctx):
    nb = ctx.solution
    # Distinct axis sizes (2, 3, 4) so applying forward dims twice fails immediately.
    raw3 = [
        [[float(i * 12 + j * 4 + k + 1) * 0.25 for k in range(4)] for j in range(3)]
        for i in range(2)
    ]

    for perm in [(2, 0, 1), (1, 2, 0), (-1, -3, -2)]:
        x = nb.tensor(raw3, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(raw3, dtype=torch.float64, requires_grad=True)
        # Exercise both unpacked and tuple calling conventions.
        y = x.permute(perm) if perm == (1, 2, 0) else x.permute(*perm)
        yt = xt.permute(*perm)
        seed_v = [
            [[float(a * 17 + b * 5 + c + 1) * 0.1 for c in range(y.shape[2])] for b in range(y.shape[1])]
            for a in range(y.shape[0])
        ]
        y.backward(nb.tensor(seed_v, dtype=dd.float64))
        yt.backward(torch.tensor(seed_v, dtype=torch.float64))
        _assert_tensor_close(y, yt, f"permute{perm} forward")
        _assert_grad_close(x.grad, xt.grad, f"permute{perm} x.grad")

    # 4-D non-involution permutation (3, 0, 2, 1) on (2, 3, 5, 4) (all distinct axis sizes).
    raw4 = [
        [
            [[float(a * 60 + b * 20 + c * 4 + d + 1) * 0.1 for d in range(4)] for c in range(5)]
            for b in range(3)
        ]
        for a in range(2)
    ]
    x4 = nb.tensor(raw4, dtype=dd.float64, requires_grad=True)
    x4t = torch.tensor(raw4, dtype=torch.float64, requires_grad=True)
    y4 = x4.permute(3, 0, 2, 1)
    y4t = x4t.permute(3, 0, 2, 1)
    s4 = [
        [
            [[float(a * 30 + b * 15 + c * 3 + d + 1) * 0.05 for d in range(3)] for c in range(5)]
            for b in range(2)
        ]
        for a in range(4)
    ]
    y4.backward(nb.tensor(s4, dtype=dd.float64))
    y4t.backward(torch.tensor(s4, dtype=torch.float64))
    _assert_grad_close(x4.grad, x4t.grad, "4-D permute(3, 0, 2, 1) grad")

    # transpose (positive and negative dims), T, and mT. Catches transpose_drops_grad.
    x = nb.tensor(raw3, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw3, dtype=torch.float64, requires_grad=True)
    y = x.transpose(0, 2).mT.transpose(-3, -1)
    yt = xt.transpose(0, 2).mT.transpose(-3, -1)
    seed_t = [
        [[float(i * 11 + j * 3 + k + 1) * 0.2 for k in range(y.shape[2])] for j in range(y.shape[1])]
        for i in range(y.shape[0])
    ]
    y.backward(nb.tensor(seed_t, dtype=dd.float64))
    yt.backward(torch.tensor(seed_t, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "transpose/mT chain grad")

    # 2-D .T wrapper
    m_v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    m = nb.tensor(m_v, dtype=dd.float64, requires_grad=True)
    mt = torch.tensor(m_v, dtype=torch.float64, requires_grad=True)
    seed_m = [[0.5, -1.0], [2.0, 0.25], [-0.75, 1.5]]
    m.T.backward(nb.tensor(seed_m, dtype=dd.float64))
    mt.T.backward(torch.tensor(seed_m, dtype=torch.float64))
    _assert_grad_close(m.grad, mt.grad, "2-D .T grad")

    check.that(
        nb.gradcheck(lambda t: t.permute(2, 0, 1).transpose(0, -1), nb.tensor(raw3, dtype=dd.float64, requires_grad=True))
        is True,
        "gradcheck must pass on permute + transpose",
    )


@case("view raises on non-contiguous transposed tensor while reshape copies and differentiates", public=True)
def view_vs_reshape_non_contiguous(ctx):
    nb = ctx.solution
    raw = [
        [[float(i * 12 + j * 4 + k + 1) * 0.2 for k in range(4)] for j in range(3)]
        for i in range(2)
    ]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    # Transposed (3, 2, 4) cannot merge dims 0 and 1 via view(), so view(6, 4) must raise RuntimeError.
    t = x.transpose(0, 1)
    check.raises(
        RuntimeError,
        lambda: t.view(6, 4),
        label="view(6, 4) on non-contiguous transposed (3, 2, 4) tensor",
    )

    # reshape(6, 4) succeeds (copies) and differentiates cleanly. Catches reshape_calls_view.
    r = t.reshape(6, 4)
    rt = xt.transpose(0, 1).reshape(6, 4)
    seed_v = [[float(i * 4 + j + 1) * 0.15 for j in range(4)] for i in range(6)]
    r.backward(nb.tensor(seed_v, dtype=dd.float64))
    rt.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_tensor_close(r, rt, "non-contiguous reshape(6, 4) forward")
    _assert_grad_close(x.grad, xt.grad, "non-contiguous reshape(6, 4) x.grad")

    # Contiguous view with -1 and flatten wrapper.
    x2 = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    x2t = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    v = x2.view(2, -1).flatten(0)
    vt = x2t.view(2, -1).flatten(0)
    s2 = [float(i + 1) * 0.1 for i in range(24)]
    v.backward(nb.tensor(s2, dtype=dd.float64))
    vt.backward(torch.tensor(s2, dtype=torch.float64))
    _assert_grad_close(x2.grad, x2t.grad, "view(2, -1).flatten(0) grad")
    check.that(
        nb.gradcheck(lambda u: u.transpose(0, 1).reshape(6, 4).view(3, -1), x2) is True,
        "gradcheck must pass on transpose -> reshape -> view",
    )

    # Non-contiguous upstream gradient into ViewBackward: reshape(2, 3, 4) -> transpose(0, 1)
    # sends a transposed (2, 3, 4) gradient back into ViewBackward reshaping to (6, 4).
    # Catches view_backward_uses_view_not_reshape mutant.
    raw64 = [[float(i * 4 + j + 1) * 0.2 for j in range(4)] for i in range(6)]
    seed324 = [
        [[float(i * 8 + j * 4 + k + 1) * 0.1 for k in range(4)] for j in range(2)]
        for i in range(3)
    ]
    x3 = nb.tensor(raw64, dtype=dd.float64, requires_grad=True)
    x3t = torch.tensor(raw64, dtype=torch.float64, requires_grad=True)
    y3 = x3.reshape(2, 3, 4).transpose(0, 1)
    y3t = x3t.reshape(2, 3, 4).transpose(0, 1)
    y3.backward(nb.tensor(seed324, dtype=dd.float64))
    y3t.backward(torch.tensor(seed324, dtype=torch.float64))
    _assert_tensor_close(y3, y3t, "reshape(2, 3, 4).transpose(0, 1) forward")
    _assert_grad_close(x3.grad, x3t.grad, "non-contiguous upstream grad into ViewBackward")


@case("squeeze, unsqueeze (positive/negative/non-1), and expand (-1 and leading axes) match PyTorch", public=True)
def squeeze_unsqueeze_and_expand(ctx):
    nb = ctx.solution
    raw = [[1.0, -2.0, 3.0], [4.0, 0.5, -1.5]]  # (2, 3)

    # unsqueeze positive and negative dims + squeeze specific dim + squeeze non-1 axis + squeeze().
    # Catches unsqueeze_drops_grad and squeeze_drops_grad.
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    u = x.unsqueeze(0).unsqueeze(-1)  # (1, 2, 3, 1)
    ut = xt.unsqueeze(0).unsqueeze(-1)
    check.equal(u.shape, (1, 2, 3, 1), label="unsqueeze shape")
    s_non1 = u.squeeze(1)  # axis 1 has size 2 -> no-op
    check.equal(s_non1.shape, (1, 2, 3, 1), label="squeeze non-1 axis is no-op")
    s_neg = s_non1.squeeze(-1)  # (1, 2, 3)
    s_all = s_neg.squeeze()  # (2, 3)
    s_allt = ut.squeeze(1).squeeze(-1).squeeze()
    seed = [[0.2, 0.4, 0.6], [0.8, 1.0, 1.2]]
    s_all.backward(nb.tensor(seed, dtype=dd.float64))
    s_allt.backward(torch.tensor(seed, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "unsqueeze/squeeze chain grad")

    # Separate checks for unsqueeze and squeeze individually (so dropping grad on either fails).
    x_u = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    y_u = x_u.unsqueeze(1)
    check.that(y_u.requires_grad and isinstance(y_u.grad_fn, nb.ViewBackward), "unsqueeze must attach ViewBackward")
    y_u.backward(nb.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]], dtype=dd.float64))
    check.that(x_u.grad is not None, "unsqueeze backward must populate x.grad")

    x_s = nb.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]], dtype=dd.float64, requires_grad=True)
    y_s = x_s.squeeze(1)
    check.that(y_s.requires_grad and isinstance(y_s.grad_fn, nb.ViewBackward), "squeeze must attach ViewBackward")
    y_s.backward(nb.tensor(seed, dtype=dd.float64))
    check.that(x_s.grad is not None and x_s.grad.shape == (2, 1, 3), "squeeze backward must restore (2, 1, 3)")

    # expand with -1 and new leading axes. Catches expand_drops_grad and expand_backward_slices_not_sums.
    v_v = [[[1.0], [2.0], [3.0]]]  # (1, 3, 1)
    v = nb.tensor(v_v, dtype=dd.float64, requires_grad=True)
    vt = torch.tensor(v_v, dtype=torch.float64, requires_grad=True)
    e = v.expand(2, 4, -1, 5)  # (2, 4, 3, 5)
    et = vt.expand(2, 4, -1, 5)
    se = [
        [
            [[float(a * 60 + b * 15 + c * 5 + d + 1) * 0.05 for d in range(5)] for c in range(3)]
            for b in range(4)
        ]
        for a in range(2)
    ]
    e.backward(nb.tensor(se, dtype=dd.float64))
    et.backward(torch.tensor(se, dtype=torch.float64))
    _assert_tensor_close(e, et, "expand(2, 4, -1, 5) forward")
    _assert_grad_close(v.grad, vt.grad, "expand(2, 4, -1, 5) v.grad")
    check.that(
        nb.gradcheck(lambda t: t.expand(2, 2, -1, 3), v) is True,
        "gradcheck must pass on expand with -1 and leading axis",
    )


@case("ViewBackward, PermuteBackward, and ExpandBackward stay differentiable under _grad_enabled=True", public=True)
def backward_nodes_differentiable(ctx):
    nb = ctx.solution
    x = nb.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
         [[-1.0, -2.0, -3.0, -4.0], [2.0, 4.0, 6.0, 8.0], [3.0, 6.0, 9.0, 12.0]]],
        dtype=dd.float64,
        requires_grad=True,
    )
    v = nb.tensor([[1.0], [2.0], [3.0]], dtype=dd.float64, requires_grad=True)
    g64 = nb.ones((6, 4), dtype=dd.float64, requires_grad=True)
    g423 = nb.ones((4, 2, 3), dtype=dd.float64, requires_grad=True)
    g234 = nb.ones((2, 3, 4), dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # ViewBackward: catches view_backward_raw_data_reshape.
        (gv,) = x.reshape(6, 4).grad_fn.apply(g64)
        check.equal(gv.shape, (2, 3, 4), label="ViewBackward.apply shape")
        check.that(
            gv.requires_grad and gv.grad_fn is not None,
            "ViewBackward.apply must use differentiable nabla reshape under _grad_enabled=True",
        )

        # PermuteBackward
        (gp,) = x.permute(2, 0, 1).grad_fn.apply(g423)
        check.equal(gp.shape, (2, 3, 4), label="PermuteBackward.apply shape")
        check.that(
            gp.requires_grad and gp.grad_fn is not None,
            "PermuteBackward.apply must use differentiable nabla permute under _grad_enabled=True",
        )

        # ExpandBackward
        (ge,) = v.expand(2, 3, 4).grad_fn.apply(g234)
        check.equal(ge.shape, (3, 1), label="ExpandBackward.apply shape")
        check.that(
            ge.requires_grad and ge.grad_fn is not None,
            "ExpandBackward.apply must use differentiable sum_to_size under _grad_enabled=True",
        )
    finally:
        nb._grad_enabled = prev


@case("chained shape pipeline with non-square (2, 3, 4) tensor matches PyTorch and gradcheck")
def chained_shape_pipeline(ctx):
    nb = ctx.solution
    raw = [
        [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]],
        [[-0.2, 0.4, -0.6, 0.8], [1.3, -0.5, 0.7, -0.9], [0.2, 1.1, -0.3, 0.6]],
    ]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    def fn(t):
        p = t.permute(2, 0, 1).transpose(0, 2)  # (3, 2, 4)
        u = p.unsqueeze(1).squeeze(1)
        r = u.reshape(6, 4).view(3, 2, 4)
        return r.flatten(1)  # (3, 8)

    out = fn(x)
    out_t = fn(xt)
    _assert_tensor_close(out, out_t, "chained shape pipeline forward")
    seed = [[float(i * 8 + j + 1) * 0.1 for j in range(8)] for i in range(3)]
    out.backward(nb.tensor(seed, dtype=dd.float64))
    out_t.backward(torch.tensor(seed, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "chained shape pipeline x.grad")
    check.that(nb.gradcheck(fn, x) is True, "gradcheck must pass on chained shape pipeline")


@case("0-D shape ops, mT error on 1-D, and non-grad forward paths")
def zero_d_and_non_grad_paths(ctx):
    nb = ctx.solution
    s = nb.tensor(3.5, dtype=dd.float64, requires_grad=True)
    st = torch.tensor(3.5, dtype=torch.float64, requires_grad=True)
    y = s.transpose(0, 0).unsqueeze(0).squeeze(0).expand(2, 3)
    yt = st.transpose(0, 0).unsqueeze(0).squeeze(0).expand(2, 3)
    seed = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    y.backward(nb.tensor(seed, dtype=dd.float64))
    yt.backward(torch.tensor(seed, dtype=torch.float64))
    _assert_grad_close(s.grad, st.grad, "0-D shape chain grad")

    # 0-D transpose must still validate out-of-range axes, and 0-D permute(()) must differentiate cleanly.
    check.raises(IndexError, lambda: s.transpose(0, 1), label="0-D transpose(0, 1)")
    sp = nb.tensor(2.25, dtype=dd.float64, requires_grad=True)
    spt = torch.tensor(2.25, dtype=torch.float64, requires_grad=True)
    sp.permute(()).backward()
    spt.permute(()).backward()
    _assert_grad_close(sp.grad, spt.grad, "0-D permute(()) grad")

    # 1-D .mT raises RuntimeError.
    v1 = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    check.raises(RuntimeError, lambda: v1.mT, label="1-D tensor.mT")

    # Non-grad inputs must produce requires_grad=False and grad_fn=None on every shape op.
    p = nb.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=dd.float64, requires_grad=False)
    for name, res in [
        ("reshape", p.reshape(4)),
        ("view", p.view(2, 2)),
        ("permute", p.permute(2, 0, 1)),
        ("transpose", p.transpose(1, 2)),
        ("squeeze", p.squeeze()),
        ("unsqueeze", p.unsqueeze(0)),
        ("expand", p.expand(3, 2, 2)),
        ("flatten", p.flatten()),
    ]:
        check.that(
            res.requires_grad is False and res.grad_fn is None,
            f"{name} on requires_grad=False tensor must return requires_grad=False and grad_fn=None",
        )


@case("float32 precision matches PyTorch 2.15 across shape operations")
def float32_accuracy(ctx):
    nb = ctx.solution
    raw = [
        [[0.5, -1.2, 2.3], [1.1, 0.4, -0.8]],
        [[-0.7, 1.8, 0.2], [2.0, -0.3, 1.5]],
    ]  # (2, 2, 3)
    v_raw = [[0.4], [-0.9], [1.6]]  # (3, 1)
    seed = [[float(i * 4 + j + 1) * 0.25 for j in range(4)] for i in range(3)]

    x = nb.tensor(raw, dtype=dd.float32, requires_grad=True)
    v = nb.tensor(v_raw, dtype=dd.float32, requires_grad=True)
    out = x.permute(2, 0, 1).reshape(3, 4) + v.expand(3, 4)
    out.backward(nb.tensor(seed, dtype=dd.float32))

    xt = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
    vt = torch.tensor(v_raw, dtype=torch.float32, requires_grad=True)
    out_t = xt.permute(2, 0, 1).reshape(3, 4) + vt.expand(3, 4)
    out_t.backward(torch.tensor(seed, dtype=torch.float32))
    _assert_tensor_close(out, out_t, "float32 forward", rtol=1e-5, atol=1e-6)
    _assert_grad_close(x.grad, xt.grad, "float32 x.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(v.grad, vt.grad, "float32 v.grad", rtol=1e-5, atol=1e-6)


@case("seeded random 3-D cyclic permutations, reshapes, and expands match PyTorch and gradcheck")
def seeded_random_shape_ops_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    def rand_nested(sh):
        if not sh:
            return rng.uniform(-2.0, 2.0)
        return [rand_nested(sh[1:]) for _ in range(sh[0])]

    configs = [
        ((2, 3, 4), (2, 0, 1), (4, 6)),
        ((2, 3, 4), (1, 2, 0), (3, 8)),
        ((3, 2, 4), (2, 0, 1), (8, 3)),
        ((2, 4, 3), (1, 2, 0), (4, 6)),
    ]
    for trial, (sh, perm, rsh) in enumerate(configs):
        x_v = rand_nested(sh)
        v_v = rand_nested((1, rsh[1]))

        x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
        v = nb.tensor(v_v, dtype=dd.float64, requires_grad=True)
        xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
        vt = torch.tensor(v_v, dtype=torch.float64, requires_grad=True)

        def fn(u, w, _p=perm, _r=rsh):
            return u.permute(*_p).reshape(*_r) * w.expand(*_r)

        out = fn(x, v)
        out_t = fn(xt, vt)
        _assert_tensor_close(out, out_t, f"trial {trial} forward")

        seed = rand_nested(out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_grad_close(x.grad, xt.grad, f"trial {trial} x.grad")
        _assert_grad_close(v.grad, vt.grad, f"trial {trial} v.grad")
        check.that(
            nb.gradcheck(fn, (x, v)) is True,
            f"trial {trial}: gradcheck failed on random shape op chain",
        )
