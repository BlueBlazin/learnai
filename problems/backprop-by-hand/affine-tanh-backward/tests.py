"""Tests for affine-tanh-backward, a lesson of the chain `backprop`.

Compares `affine_forward`/`backward`, `tanh_forward`/`backward`, and
`affine_tanh_forward`/`backward` against both central finite differences and
`torch.autograd` in float64, treating every `cache` as strictly opaque.

Which case is written for which mutant:
    dW_wrong_transpose          worked_example, non_square_affine
    dx_untransposed_W           worked_example, non_square_affine
    db_averaged_not_summed      worked_example, non_square_affine
    db_wrong_axis               worked_example, non_square_affine, size_one_axes
    tanh_uses_input_not_output  worked_example, tanh_ranks_and_saturation
    tanh_forgets_dout           worked_example, tanh_ranks_and_saturation
    affine_tanh_wrong_order     worked_example, affine_tanh_composition
    missing_shape_check         shape_mismatch_errors
    uses_autograd               forbidden_source guard on every case
"""

import numpy as np
import torch

from learnai.judge import case, check

RTOL = 1e-10
ATOL = 1e-10
GRAD_TOL = 1e-7


def _torch_f64(arr, requires_grad=False):
    return torch.tensor(
        np.asarray(arr, dtype=np.float64), dtype=torch.float64, requires_grad=requires_grad
    )


def _central_grad(f, x, h=1e-5):
    x_arr = np.array(x, dtype=np.float64, copy=True)
    grad = np.zeros_like(x_arr, dtype=np.float64)
    for idx in np.ndindex(x_arr.shape):
        orig = x_arr[idx]
        x_arr[idx] = orig + h
        fp = float(f(x_arr.copy()))
        x_arr[idx] = orig - h
        fm = float(f(x_arr.copy()))
        x_arr[idx] = orig
        grad[idx] = (fp - fm) / (2.0 * h)
    return grad


def _rel_err(a, n, eps=1e-8):
    a = np.asarray(a, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)
    if a.size == 0:
        return 0.0
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(n))), eps)
    return float(np.max(np.abs(a - n))) / scale


def _check_numeric(f, x, analytic, label):
    num = _central_grad(f, x)
    check.shape(analytic, x.shape, label=label)
    err = _rel_err(analytic, num)
    check.that(
        err <= GRAD_TOL,
        f"{label}: central-difference check failed with rel_error={err:.3e} > {GRAD_TOL:.0e}",
    )


def _check_f64(arr, shape, label):
    is_f64_array = isinstance(arr, np.ndarray) and arr.dtype == np.float64
    is_f64_scalar = shape == () and isinstance(arr, np.float64)
    check.that(
        is_f64_array or is_f64_scalar,
        f"{label}: expected float64 array, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(np.asarray(arr), shape, label=label)


@case("worked example: distinct axes (B=2, D=3, H=4) for affine, tanh, and affine_tanh", public=True)
def worked_example(ctx):
    bp = ctx.solution
    x = np.array([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]], dtype=np.float64)
    W = np.array(
        [[0.5, -0.5, 1.0, 0.0], [1.0, 0.0, -0.5, 0.5], [-1.0, 2.0, 0.0, -1.0]], dtype=np.float64
    )
    b = np.array([0.25, -0.5, 0.0, 0.5], dtype=np.float64)
    dh = np.array([[1.0, -0.5, 0.0, 2.0], [0.5, 2.0, -1.0, 0.0]], dtype=np.float64)

    # 1. Affine alone
    pre, aff_cache = bp.affine_forward(x, W, b)
    _check_f64(pre, (2, 4), "affine_forward out")
    dx_a, dW_a, db_a = bp.affine_backward(dh, aff_cache)
    _check_f64(dx_a, x.shape, "affine_backward dx")
    _check_f64(dW_a, W.shape, "affine_backward dW")
    _check_f64(db_a, b.shape, "affine_backward db")

    xt, Wt, bt = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
    pre_t = xt @ Wt + bt
    (pre_t * _torch_f64(dh)).sum().backward()
    check.allclose(pre, pre_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="affine_forward pre")
    check.allclose(dx_a, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_backward dx")
    check.allclose(dW_a, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_backward dW")
    check.allclose(db_a, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_backward db")

    # 2. Composed affine_tanh
    h, at_cache = bp.affine_tanh_forward(x, W, b)
    _check_f64(h, (2, 4), "affine_tanh_forward h")
    dx, dW, db = bp.affine_tanh_backward(dh, at_cache)

    xt2, Wt2, bt2 = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
    ht = torch.tanh(xt2 @ Wt2 + bt2)
    (ht * _torch_f64(dh)).sum().backward()
    check.allclose(h, ht.detach().numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh_forward h")
    check.allclose(dx, xt2.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh_backward dx")
    check.allclose(dW, Wt2.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh_backward dW")
    check.allclose(db, bt2.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh_backward db")

    _check_numeric(
        lambda z: float(np.sum(bp.affine_tanh_forward(z, W, b)[0] * dh)), x, dx, "numeric dx"
    )
    _check_numeric(
        lambda z: float(np.sum(bp.affine_tanh_forward(x, z, b)[0] * dh)), W, dW, "numeric dW"
    )
    _check_numeric(
        lambda z: float(np.sum(bp.affine_tanh_forward(x, W, z)[0] * dh)), b, db, "numeric db"
    )


@case("affine forward and backward on non-square shapes (B=3, D=4, H=5)", public=True)
def non_square_affine(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for B, D, H in [(3, 4, 5), (5, 3, 2)]:
        x = rng.normal(size=(B, D))
        W = rng.normal(size=(D, H))
        b = rng.normal(size=(H,))
        dout = rng.normal(size=(B, H))

        out, cache = bp.affine_forward(x, W, b)
        dx_raw, dW_raw, db_raw = bp.affine_backward(dout, cache)

        _check_f64(out, (B, H), f"affine_forward ({B},{D},{H})")
        _check_f64(dx_raw, (B, D), f"affine_backward dx ({B},{D},{H})")
        _check_f64(dW_raw, (D, H), f"affine_backward dW ({B},{D},{H})")
        _check_f64(db_raw, (H,), f"affine_backward db ({B},{D},{H})")
        dx, dW, db = dx_raw.copy(), dW_raw.copy(), db_raw.copy()

        # Calling backward twice with the same cache must return identical results
        dx2, dW2, db2 = bp.affine_backward(dout, cache)
        check.allclose(dx2, dx, rtol=RTOL, atol=ATOL, label="affine_backward repeat call dx")
        check.allclose(dW2, dW, rtol=RTOL, atol=ATOL, label="affine_backward repeat call dW")
        check.allclose(db2, db, rtol=RTOL, atol=ATOL, label="affine_backward repeat call db")

        _check_numeric(
            lambda z, W=W, b=b, dout=dout: float(np.sum(bp.affine_forward(z, W, b)[0] * dout)),
            x,
            dx,
            f"affine numeric dx ({B},{D},{H})",
        )
        _check_numeric(
            lambda z, x=x, b=b, dout=dout: float(np.sum(bp.affine_forward(x, z, b)[0] * dout)),
            W,
            dW,
            f"affine numeric dW ({B},{D},{H})",
        )
        _check_numeric(
            lambda z, x=x, W=W, dout=dout: float(np.sum(bp.affine_forward(x, W, z)[0] * dout)),
            b,
            db,
            f"affine numeric db ({B},{D},{H})",
        )

        xt, Wt, bt = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
        out_t = xt @ Wt + bt
        (out_t * _torch_f64(dout)).sum().backward()
        check.allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label="affine out")
        check.allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine dx vs torch")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine dW vs torch")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine db vs torch")


@case("size-1 axes on every dimension: (1,4,1), (1,3,5), (3,1,4), (2,5,1)", public=True)
def size_one_axes(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for B, D, H in [(1, 4, 1), (1, 3, 5), (3, 1, 4), (2, 5, 1)]:
        x = rng.normal(scale=0.6, size=(B, D))
        W = rng.normal(scale=0.6, size=(D, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh = rng.normal(size=(B, H))

        h, cache = bp.affine_tanh_forward(x, W, b)
        dx, dW, db = bp.affine_tanh_backward(dh, cache)

        xt, Wt, bt = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
        ht = torch.tanh(xt @ Wt + bt)
        (ht * _torch_f64(dh)).sum().backward()
        check.allclose(h, ht.detach().numpy(), rtol=RTOL, atol=ATOL, label=f"h ({B},{D},{H})")
        check.allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"dx ({B},{D},{H})")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"dW ({B},{D},{H})")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"db ({B},{D},{H})")


@case("tanh forward and backward across 0-d to 3-d ranks and saturated inputs", public=True)
def tanh_ranks_and_saturation(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for shape in [(), (5,), (3, 4), (2, 3, 5)]:
        x = rng.normal(scale=0.9, size=shape)
        dout = rng.normal(size=shape)
        out, cache = bp.tanh_forward(x)
        dx_raw = bp.tanh_backward(dout, cache)
        _check_f64(out, shape, f"tanh_forward {shape}")
        _check_f64(dx_raw, shape, f"tanh_backward {shape}")
        dx = np.array(dx_raw, dtype=np.float64, copy=True)

        # Calling tanh_backward twice with the same cache must not mutate cached state
        dx_repeat = bp.tanh_backward(dout, cache)
        check.allclose(
            dx_repeat,
            dx,
            rtol=RTOL,
            atol=ATOL,
            label=f"tanh_backward repeat call {shape} (must not mutate cache)",
        )

        _check_numeric(
            lambda z, dout=dout: float(np.sum(bp.tanh_forward(z)[0] * dout)),
            x,
            dx,
            f"tanh numeric dx {shape}",
        )
        xt = _torch_f64(x, True)
        out_t = torch.tanh(xt)
        (out_t * _torch_f64(dout)).sum().backward()
        check.allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL, label=f"tanh out {shape}")
        check.allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"tanh dx {shape}")

    # Saturated regime: |x| up to 10 catches 1 - x^2 instead of 1 - tanh(x)^2
    x_sat = np.array([-10.0, -5.0, 0.0, 5.0, 10.0], dtype=np.float64)
    dout_sat = np.array([1.5, -0.7, 2.0, 0.3, -1.2], dtype=np.float64)
    out_sat, cache_sat = bp.tanh_forward(x_sat)
    dx_sat = np.array(bp.tanh_backward(dout_sat, cache_sat), dtype=np.float64, copy=True)
    dx_sat_repeat = bp.tanh_backward(dout_sat, cache_sat)
    check.allclose(
        dx_sat_repeat,
        dx_sat,
        rtol=RTOL,
        atol=ATOL,
        label="tanh_backward saturated repeat call",
    )
    xt = _torch_f64(x_sat, True)
    (torch.tanh(xt) * _torch_f64(dout_sat)).sum().backward()
    check.allclose(
        out_sat, torch.tanh(xt).detach().numpy(), rtol=RTOL, atol=ATOL, label="tanh saturated out"
    )
    check.allclose(
        dx_sat,
        xt.grad.numpy(),
        rtol=RTOL,
        atol=ATOL,
        label="tanh saturated dx (must use 1 - tanh(x)^2, not 1 - x^2)",
    )


@case("ValueError on rank mismatches, bad inner dims, and broadcastable wrong shapes", public=True)
def shape_mismatch_errors(ctx):
    bp = ctx.solution
    # Wrong ndims
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((3,)),
        np.ones((3, 4)),
        np.ones((4,)),
        label="affine_forward 1-d x",
    )
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((2, 3)),
        np.ones((2, 3, 4)),
        np.ones((4,)),
        label="affine_forward 3-d W",
    )
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((2, 3)),
        np.ones((3, 4)),
        np.ones((1, 4)),
        label="affine_forward 2-d b",
    )
    # Incompatible sizes (including broadcastable b of shape (1,))
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((2, 3)),
        np.ones((4, 5)),
        np.ones((5,)),
        label="affine_forward x.shape[1] != W.shape[0]",
    )
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((2, 3)),
        np.ones((3, 5)),
        np.ones((4,)),
        label="affine_forward W.shape[1] != b.shape[0]",
    )
    check.raises(
        ValueError,
        bp.affine_forward,
        np.ones((2, 3)),
        np.ones((3, 5)),
        np.ones((1,)),
        label="affine_forward broadcastable b shape (1,) when H=5",
    )

    # Backward shape mismatches (including broadcastable (1, 5) and (1, 3))
    _, aff_cache = bp.affine_forward(np.ones((2, 3)), np.ones((3, 5)), np.ones((5,)))
    check.raises(
        ValueError, bp.affine_backward, np.ones((2, 4)), aff_cache, label="affine_backward bad H"
    )
    check.raises(
        ValueError,
        bp.affine_backward,
        np.ones((1, 5)),
        aff_cache,
        label="affine_backward broadcastable (1, 5) when B=2",
    )

    _, t_cache = bp.tanh_forward(np.ones((2, 3)))
    check.raises(
        ValueError, bp.tanh_backward, np.ones((3, 2)), t_cache, label="tanh_backward transposed dout"
    )
    check.raises(
        ValueError,
        bp.tanh_backward,
        np.ones((1, 3)),
        t_cache,
        label="tanh_backward broadcastable (1, 3) when out is (2, 3)",
    )

    # Invalid shapes for affine_tanh_forward (including broadcastable b of shape (1,))
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((3,)),
        np.ones((3, 4)),
        np.ones((4,)),
        label="affine_tanh_forward 1-d x",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 2, 3)),
        np.ones((3, 4)),
        np.ones((4,)),
        label="affine_tanh_forward 3-d x",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 3)),
        np.ones((2, 3, 4)),
        np.ones((4,)),
        label="affine_tanh_forward 3-d W",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 3)),
        np.ones((3, 4)),
        np.ones((1, 4)),
        label="affine_tanh_forward 2-d b",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 3)),
        np.ones((4, 5)),
        np.ones((5,)),
        label="affine_tanh_forward x.shape[1] != W.shape[0]",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 3)),
        np.ones((3, 5)),
        np.ones((4,)),
        label="affine_tanh_forward W.shape[1] != b.shape[0]",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_forward,
        np.ones((2, 3)),
        np.ones((3, 5)),
        np.ones((1,)),
        label="affine_tanh_forward broadcastable b shape (1,) when H=5",
    )

    _, at_cache = bp.affine_tanh_forward(np.ones((2, 3)), np.ones((3, 5)), np.ones((5,)))
    check.raises(
        ValueError,
        bp.affine_tanh_backward,
        np.ones((2, 4)),
        at_cache,
        label="affine_tanh_backward wrong dh shape",
    )
    check.raises(
        ValueError,
        bp.affine_tanh_backward,
        np.ones((1, 5)),
        at_cache,
        label="affine_tanh_backward broadcastable (1, 5) when B=2",
    )


@case("float32 and Python list inputs promote to float64 outputs")
def dtype_promotion_and_lists(ctx):
    bp = ctx.solution
    x_list = [[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]]
    W_list = [[0.5, -0.5, 1.0, 0.0], [1.0, 0.0, -0.5, 0.5], [-1.0, 2.0, 0.0, -1.0]]
    b_list = [0.25, -0.5, 0.0, 0.5]
    dh_list = [[1.0, -0.5, 0.0, 2.0], [0.5, 2.0, -1.0, 0.0]]

    x64 = np.array(x_list, dtype=np.float64)
    W64 = np.array(W_list, dtype=np.float64)
    b64 = np.array(b_list, dtype=np.float64)
    dh64 = np.array(dh_list, dtype=np.float64)

    for tag, x_in, W_in, b_in, dh_in in [
        ("Python lists", x_list, W_list, b_list, dh_list),
        (
            "float32 arrays",
            x64.astype(np.float32),
            W64.astype(np.float32),
            b64.astype(np.float32),
            dh64.astype(np.float32),
        ),
    ]:
        pre, aff_cache = bp.affine_forward(x_in, W_in, b_in)
        _check_f64(pre, (2, 4), f"affine_forward ({tag})")
        dx_a, dW_a, db_a = bp.affine_backward(dh_in, aff_cache)
        _check_f64(dx_a, (2, 3), f"affine_backward dx ({tag})")
        _check_f64(dW_a, (3, 4), f"affine_backward dW ({tag})")
        _check_f64(db_a, (4,), f"affine_backward db ({tag})")
        check.allclose(pre, x64 @ W64 + b64, rtol=RTOL, atol=ATOL, label=f"affine out ({tag})")

        t_out, t_cache = bp.tanh_forward(x_in)
        _check_f64(t_out, (2, 3), f"tanh_forward ({tag})")
        t_dx = bp.tanh_backward(x_in, t_cache)
        _check_f64(t_dx, (2, 3), f"tanh_backward ({tag})")
        check.allclose(t_out, np.tanh(x64), rtol=RTOL, atol=ATOL, label=f"tanh out ({tag})")

        h, at_cache = bp.affine_tanh_forward(x_in, W_in, b_in)
        _check_f64(h, (2, 4), f"affine_tanh_forward ({tag})")
        dx, dW, db = bp.affine_tanh_backward(dh_in, at_cache)
        _check_f64(dx, (2, 3), f"affine_tanh_backward dx ({tag})")
        _check_f64(dW, (3, 4), f"affine_tanh_backward dW ({tag})")
        _check_f64(db, (4,), f"affine_tanh_backward db ({tag})")
        check.allclose(
            h, np.tanh(x64 @ W64 + b64), rtol=RTOL, atol=ATOL, label=f"affine_tanh out ({tag})"
        )


@case("affine_tanh composition on non-square shapes and cache reuse")
def affine_tanh_composition(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for B, D, H in [(4, 6, 3), (3, 5, 7)]:
        x = rng.normal(scale=0.5, size=(B, D))
        W = rng.normal(scale=0.5, size=(D, H))
        b = rng.normal(scale=0.3, size=(H,))
        dh = rng.normal(size=(B, H))

        h, cache = bp.affine_tanh_forward(x, W, b)
        dx_raw, dW_raw, db_raw = bp.affine_tanh_backward(dh, cache)
        dx, dW, db = dx_raw.copy(), dW_raw.copy(), db_raw.copy()
        # Repeat backward call with scaled dh to confirm cache was not mutated
        dx2, dW2, db2 = bp.affine_tanh_backward(2.0 * dh, cache)
        check.allclose(dx2, 2.0 * dx, rtol=RTOL, atol=ATOL, label="affine_tanh repeat call dx")
        check.allclose(dW2, 2.0 * dW, rtol=RTOL, atol=ATOL, label="affine_tanh repeat call dW")
        check.allclose(db2, 2.0 * db, rtol=RTOL, atol=ATOL, label="affine_tanh repeat call db")

        _check_numeric(
            lambda z, W=W, b=b, dh=dh: float(np.sum(bp.affine_tanh_forward(z, W, b)[0] * dh)),
            x,
            dx,
            f"affine_tanh numeric dx ({B},{D},{H})",
        )
        _check_numeric(
            lambda z, x=x, b=b, dh=dh: float(np.sum(bp.affine_tanh_forward(x, z, b)[0] * dh)),
            W,
            dW,
            f"affine_tanh numeric dW ({B},{D},{H})",
        )
        _check_numeric(
            lambda z, x=x, W=W, dh=dh: float(np.sum(bp.affine_tanh_forward(x, W, z)[0] * dh)),
            b,
            db,
            f"affine_tanh numeric db ({B},{D},{H})",
        )

        xt, Wt, bt = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
        ht = torch.tanh(xt @ Wt + bt)
        (ht * _torch_f64(dh)).sum().backward()
        check.allclose(h, ht.detach().numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh h")
        check.allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh dx vs torch")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh dW vs torch")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="affine_tanh db vs torch")


@case("random shapes match central differences and torch.autograd in float64")
def random_layers_vs_torch_and_numeric(ctx):
    bp = ctx.solution
    shape_pool = [(2, 3, 5), (4, 2, 3), (3, 5, 2), (1, 4, 6)]

    def prop(rng):
        B, D, H = shape_pool[int(rng.integers(0, len(shape_pool)))]
        x = rng.normal(scale=0.6, size=(B, D))
        W = rng.normal(scale=0.6, size=(D, H))
        b = rng.normal(scale=0.4, size=(H,))
        dh = rng.normal(size=(B, H))

        h, cache = bp.affine_tanh_forward(x, W, b)
        dx, dW, db = bp.affine_tanh_backward(dh, cache)

        xt, Wt, bt = _torch_f64(x, True), _torch_f64(W, True), _torch_f64(b, True)
        ht = torch.tanh(xt @ Wt + bt)
        (ht * _torch_f64(dh)).sum().backward()
        check.allclose(h, ht.detach().numpy(), rtol=RTOL, atol=ATOL, label="random h")
        check.allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dx")
        check.allclose(dW, Wt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dW")
        check.allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random db")

        _check_numeric(
            lambda z: float(np.sum(bp.affine_tanh_forward(x, z, b)[0] * dh)), W, dW, "random num dW"
        )

    check.forall(prop, trials=8)
