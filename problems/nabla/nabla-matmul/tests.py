"""Tests for nabla-matmul, a lesson of the chain `nabla`."""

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


def _rand_nested(rng, shape, lo=-1.2, hi=1.2):
    if not shape:
        return round(rng.uniform(lo, hi), 4)
    return [_rand_nested(rng, shape[1:], lo, hi) for _ in range(shape[0])]


def _check_matmul_pair(nb, a_v, b_v, seed_v, label, *, dtype_dd=dd.float64, dtype_pt=torch.float64, rtol=1e-9, atol=1e-9, run_gradcheck=True):
    a = nb.tensor(a_v, dtype=dtype_dd, requires_grad=True)
    b = nb.tensor(b_v, dtype=dtype_dd, requires_grad=True)
    at = torch.tensor(a_v, dtype=dtype_pt, requires_grad=True)
    bt = torch.tensor(b_v, dtype=dtype_pt, requires_grad=True)

    out = a @ b
    out_t = at @ bt
    check.that(isinstance(out.grad_fn, nb.MatmulBackward), f"{label}: matmul must attach MatmulBackward")
    _assert_tensor_close(out, out_t, f"{label} forward", rtol=rtol, atol=atol)

    out.backward(nb.tensor(seed_v, dtype=dtype_dd))
    out_t.backward(torch.tensor(seed_v, dtype=dtype_pt))
    _assert_grad_close(a.grad, at.grad, f"{label} a.grad", rtol=rtol, atol=atol)
    _assert_grad_close(b.grad, bt.grad, f"{label} b.grad", rtol=rtol, atol=atol)

    if run_gradcheck and dtype_dd is dd.float64:
        check.that(nb.gradcheck(lambda u, v: u @ v, (a, b)) is True, f"{label}: gradcheck failed")


@case("worked example: 2-D (2, 3) @ (3, 4) and 1-D by 2-D (3,) @ (3, 4) match PyTorch", public=True)
def worked_example(ctx):
    nb = ctx.solution
    # Part 1: (2, 3) @ (3, 4)
    a_v = [[1.0, 2.0, 0.0], [-1.0, 0.0, 3.0]]
    b_v = [[2.0, 0.0, 1.0, -1.0], [1.0, 3.0, 0.0, 2.0], [0.0, 1.0, 2.0, 1.0]]
    g_v = [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, -1.0, 2.0]]
    _check_matmul_pair(nb, a_v, b_v, g_v, "worked 2D (2,3)@(3,4)")

    # Part 2: (3,) @ (3, 4). Catches skips_1d_unsqueeze and wrong_1d_squeeze_axis.
    v_v = [1.0, -2.0, 3.0]
    gv_v = [2.0, 1.0, 0.0, -1.0]
    _check_matmul_pair(nb, v_v, b_v, gv_v, "worked 1D@2D (3,)@(3,4)")

    # Given Tensor.matmul forwarding method and module matmul agree with @.
    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    m_res = a.matmul(b)
    m_res.backward(nb.tensor(g_v, dtype=dd.float64))
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    at.matmul(bt).backward(torch.tensor(g_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "Tensor.matmul a.grad")
    _assert_grad_close(b.grad, bt.grad, "Tensor.matmul b.grad")


@case("1-D dot product, 2-D @ 1-D, 3-D @ 1-D, and 1-D @ 3-D match PyTorch and gradcheck", public=True)
def one_d_combinations(ctx):
    nb = ctx.solution
    rng = random.Random(101)
    # 1D @ 1D dot product (catches wrong_1d_dot_grad).
    _check_matmul_pair(
        nb,
        [1.5, -2.0, 0.5, 3.0],
        [-0.5, 1.0, 4.0, -1.5],
        2.5,
        "1D@1D (4,)@(4,)",
    )
    # 2D @ 1D (2, 4) @ (4,) -> (2,).
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (2, 4)),
        _rand_nested(rng, (4,)),
        _rand_nested(rng, (2,)),
        "2D@1D (2,4)@(4,)",
    )
    # 3D @ 1D (2, 3, 4) @ (4,) -> (2, 3).
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (2, 3, 4)),
        _rand_nested(rng, (4,)),
        _rand_nested(rng, (2, 3)),
        "3D@1D (2,3,4)@(4,)",
    )
    # 1D @ 3D (4,) @ (2, 4, 5) -> (2, 5).
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (4,)),
        _rand_nested(rng, (2, 4, 5)),
        _rand_nested(rng, (2, 5)),
        "1D@3D (4,)@(2,4,5)",
    )
    # Size-1 axis cases catch squeeze() without an explicit axis argument.
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (1,)),
        _rand_nested(rng, (1, 4)),
        _rand_nested(rng, (4,)),
        "1D@2D size-1 (1,)@(1,4)",
    )
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (1, 1, 3)),
        _rand_nested(rng, (3,)),
        _rand_nested(rng, (1, 1)),
        "3D@1D size-1 (1,1,3)@(3,)",
    )
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (2, 1)),
        _rand_nested(rng, (1,)),
        _rand_nested(rng, (2,)),
        "2D@1D size-1 (2,1)@(1,)",
    )


@case("batched and broadcast matmul (3D@2D, 2D@3D, and 4D@3D) match PyTorch and gradcheck", public=True)
def batched_and_broadcast_matmul(ctx):
    nb = ctx.solution
    rng = random.Random(202)
    # Catches uses_full_T_instead_of_mT and missing batch un-broadcasting.
    for sa, sb, sout, do_gc in [
        ((2, 3, 4), (4, 5), (2, 3, 5), False),
        ((3, 4), (2, 4, 5), (2, 3, 5), False),
        ((2, 1, 3, 4), (5, 4, 6), (2, 5, 3, 6), False),
        ((2, 1, 3, 2), (4, 2, 1), (2, 4, 3, 1), True),
    ]:
        _check_matmul_pair(
            nb,
            _rand_nested(rng, sa),
            _rand_nested(rng, sb),
            _rand_nested(rng, sout),
            f"batched {sa}@{sb}",
            run_gradcheck=do_gc,
        )


@case("square 2-D matrix product catches omitted transposes with numeric values", public=True)
def square_transpose_check(ctx):
    nb = ctx.solution
    # Deliberately asymmetric square matrices so omitting .mT runs and yields wrong numbers
    # instead of only raising a shape error (catches forgets_transpose cleanly).
    a_v = [[1.0, 2.0, -1.0], [0.5, -1.5, 3.0], [2.0, 0.0, 1.0]]
    b_v = [[2.0, -1.0, 0.5], [1.0, 3.0, -2.0], [-0.5, 1.5, 2.5]]
    g_v = [[1.0, -2.0, 0.5], [3.0, 1.0, -1.0], [-0.5, 2.0, 1.5]]
    _check_matmul_pair(nb, a_v, b_v, g_v, "square (3,3)@(3,3)", run_gradcheck=False)


@case("non-grad operand on either side and TypeError for non-Tensor inputs", public=True)
def non_grad_operands_and_type_error(ctx):
    nb = ctx.solution
    a_v = [[1.0, -2.0, 0.5], [3.0, 1.0, -1.5]]
    b_v = [[0.5, 1.5, -1.0, 2.0], [-2.0, 0.5, 1.0, -0.5], [1.0, -1.5, 2.0, 0.5]]
    g_v = [[1.0, 2.0, -1.0, 0.5], [-0.5, 1.0, 2.0, -1.5]]

    # Only a requires grad (catches requires_both_grads).
    a1 = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b1 = nb.tensor(b_v, dtype=dd.float64, requires_grad=False)
    out1 = a1 @ b1
    check.that(
        out1.requires_grad and isinstance(out1.grad_fn, nb.MatmulBackward),
        "matmul must attach MatmulBackward when only left operand requires grad",
    )
    out1.backward(nb.tensor(g_v, dtype=dd.float64))
    a1t = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    b1t = torch.tensor(b_v, dtype=torch.float64, requires_grad=False)
    (a1t @ b1t).backward(torch.tensor(g_v, dtype=torch.float64))
    _assert_grad_close(a1.grad, a1t.grad, "only left requires_grad: a.grad")
    check.that(b1.grad is None, "non-grad right operand must keep .grad=None")

    # Only b requires grad.
    a2 = nb.tensor(a_v, dtype=dd.float64, requires_grad=False)
    b2 = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    out2 = a2 @ b2
    check.that(
        out2.requires_grad and isinstance(out2.grad_fn, nb.MatmulBackward),
        "matmul must attach MatmulBackward when only right operand requires grad",
    )
    out2.backward(nb.tensor(g_v, dtype=dd.float64))
    a2t = torch.tensor(a_v, dtype=torch.float64, requires_grad=False)
    b2t = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    (a2t @ b2t).backward(torch.tensor(g_v, dtype=torch.float64))
    check.that(a2.grad is None, "non-grad left operand must keep .grad=None")
    _assert_grad_close(b2.grad, b2t.grad, "only right requires_grad: b.grad")

    # Neither requires grad -> non-differentiable output.
    out_ng = a2 @ b1
    check.that(
        out_ng.requires_grad is False and out_ng.grad_fn is None,
        "matmul of two non-grad tensors must return requires_grad=False and grad_fn=None",
    )

    # _grad_enabled=False must suppress graph attachment even when inputs require grad.
    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        out_dis = a1 @ b2
        check.that(
            out_dis.requires_grad is False and out_dis.grad_fn is None,
            "matmul with _grad_enabled=False must return requires_grad=False and grad_fn=None",
        )
    finally:
        nb._grad_enabled = prev

    # Non-Tensor arguments raise TypeError.
    check.raises(TypeError, lambda: nb.matmul(a1, [[1.0]]), label="matmul(Tensor, list) raises TypeError")
    check.raises(TypeError, lambda: nb.matmul(2.0, b1), label="matmul(float, Tensor) raises TypeError")


@case("MatmulBackward.apply stays differentiable under _grad_enabled=True and returns None for non-grad edges")
def backward_differentiable_and_none_edges(ctx):
    nb = ctx.solution
    a = nb.tensor([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[2.0, -1.0, 0.5, 1.0], [1.0, 0.5, -2.0, 0.5], [-1.0, 2.0, 1.0, -0.5]], dtype=dd.float64, requires_grad=True)
    a_no = nb.tensor(a.tolist(), dtype=dd.float64, requires_grad=False)
    b_no = nb.tensor(b.tolist(), dtype=dd.float64, requires_grad=False)
    g_req = nb.ones((2, 4), dtype=dd.float64, requires_grad=True)
    g_no = nb.ones((2, 4), dtype=dd.float64, requires_grad=False)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        node = (a @ b).grad_fn
        # 1. With grad.requires_grad=True (catches raw_data_math).
        ga, gb = node.apply(g_req)
        check.that(
            ga is not None and ga.requires_grad and ga.grad_fn is not None,
            "MatmulBackward.apply must return differentiable ga when _grad_enabled=True and grad.requires_grad=True",
        )
        check.that(
            gb is not None and gb.requires_grad and gb.grad_fn is not None,
            "MatmulBackward.apply must return differentiable gb when _grad_enabled=True and grad.requires_grad=True",
        )

        # 2. With grad.requires_grad=False while saved a, b require grad (catches detaches_saved_operands).
        ga2, gb2 = node.apply(g_no)
        check.that(
            ga2 is not None and ga2.requires_grad and ga2.grad_fn is not None,
            "MatmulBackward.apply must not detach saved b: ga must stay differentiable when b.requires_grad=True",
        )
        check.that(
            gb2 is not None and gb2.requires_grad and gb2.grad_fn is not None,
            "MatmulBackward.apply must not detach saved a: gb must stay differentiable when a.requires_grad=True",
        )

        # 3. Non-grad edge returns None (catches ignores_non_grad_edge).
        ga_only, gb_none = (a @ b_no).grad_fn.apply(g_req)
        check.that(
            ga_only is not None and gb_none is None,
            "MatmulBackward.apply must return (Tensor, None) when only left operand requires grad",
        )
        ga_none, gb_only = (a_no @ b).grad_fn.apply(g_req)
        check.that(
            ga_none is None and gb_only is not None,
            "MatmulBackward.apply must return (None, Tensor) when only right operand requires grad",
        )

        # 4. Also check 1-D dot product stays differentiable with non-grad g and returns None for non-grad edges.
        u = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
        v = nb.tensor([4.0, 5.0, 6.0], dtype=dd.float64, requires_grad=True)
        u_no = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=False)
        v_no = nb.tensor([4.0, 5.0, 6.0], dtype=dd.float64, requires_grad=False)
        gu, gv = (u @ v).grad_fn.apply(nb.tensor(1.0, dtype=dd.float64, requires_grad=False))
        check.that(
            gu.requires_grad and gu.grad_fn is not None and gv.requires_grad and gv.grad_fn is not None,
            "1-D dot product MatmulBackward.apply must keep saved operands differentiable under _grad_enabled=True",
        )
        gu_only, gv_none = (u @ v_no).grad_fn.apply(nb.tensor(1.0, dtype=dd.float64, requires_grad=True))
        check.that(
            gu_only is not None and gv_none is None,
            "1-D dot product MatmulBackward.apply must return (Tensor, None) when only left operand requires grad",
        )
        gu_none, gv_only = (u_no @ v).grad_fn.apply(nb.tensor(1.0, dtype=dd.float64, requires_grad=True))
        check.that(
            gu_none is None and gv_only is not None,
            "1-D dot product MatmulBackward.apply must return (None, Tensor) when only right operand requires grad",
        )
    finally:
        nb._grad_enabled = prev


@case("self-product fan-out (a @ a.mT) and chained matmuls accumulate gradients accurately")
def self_product_and_chain(ctx):
    nb = ctx.solution
    rng = random.Random(303)
    x_v = _rand_nested(rng, (2, 3, 4))
    w_v = _rand_nested(rng, (4, 5))
    seed_v = _rand_nested(rng, (2, 3, 5))

    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)

    # Fan-out on x (used on both sides of x @ x.mT) composed with batched @ 2D.
    out = (x @ x.mT) @ (x @ w)
    out_t = (xt @ xt.mT) @ (xt @ wt)
    _assert_tensor_close(out, out_t, "chained self-product forward")
    out.backward(nb.tensor(seed_v, dtype=dd.float64))
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "chained self-product x.grad")
    _assert_grad_close(w.grad, wt.grad, "chained self-product w.grad")
    xs = nb.tensor(_rand_nested(rng, (2, 3)), dtype=dd.float64, requires_grad=True)
    ws = nb.tensor(_rand_nested(rng, (3, 4)), dtype=dd.float64, requires_grad=True)
    check.that(nb.gradcheck(lambda u, v: (u @ u.mT) @ (u @ v), (xs, ws)) is True, "gradcheck failed on chained matmul")


@case("float32 precision matches PyTorch 2.15 on batched broadcast matmul")
def float32_accuracy(ctx):
    nb = ctx.solution
    rng = random.Random(404)
    _check_matmul_pair(
        nb,
        _rand_nested(rng, (2, 1, 3, 4)),
        _rand_nested(rng, (5, 4, 6)),
        _rand_nested(rng, (2, 5, 3, 6)),
        "float32 (2,1,3,4)@(5,4,6)",
        dtype_dd=dd.float32,
        dtype_pt=torch.float32,
        rtol=1e-5,
        atol=1e-6,
        run_gradcheck=False,
    )


@case("seeded random rank combinations match PyTorch 2.15 and gradcheck")
def seeded_random_rank_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    shapes = [
        ((5,), (5,), (), True),
        ((4,), (4, 3), (3,), True),
        ((3, 5), (5,), (3,), False),
        ((2, 3, 4), (4,), (2, 3), False),
        ((4,), (3, 4, 2), (3, 2), False),
        ((2, 3, 4), (2, 4, 5), (2, 3, 5), False),
        ((1, 2, 3), (4, 3, 5), (4, 2, 5), False),
    ]
    for sa, sb, sout, do_gc in shapes:
        _check_matmul_pair(
            nb,
            _rand_nested(rng, sa),
            _rand_nested(rng, sb),
            _rand_nested(rng, sout),
            f"random {sa}@{sb}",
            run_gradcheck=do_gc,
        )
