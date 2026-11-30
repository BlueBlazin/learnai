"""Tests for softmax-xent-backward, a lesson of the chain `backprop`.

Compares `softmax`, `log_softmax`, `softmax_cross_entropy_forward`, and
`softmax_cross_entropy_backward` against both central finite differences and
`torch.nn.functional.cross_entropy` + `torch.autograd` in float64, keeping `cache` opaque.

Which case is written for which mutant:
    naive_exp_overflow          extreme_logits_stability, shift_invariance_and_softmax_properties
    log_of_softmax_underflow    extreme_logits_stability
    missing_mean_division       worked_example, shapes_1d_2d_3d_and_dloss
    divides_by_vocab_not_n      worked_example, shapes_1d_2d_3d_and_dloss
    ignores_dloss               shapes_1d_2d_3d_and_dloss
    mutates_cached_probs        cache_reusability
    missing_target_validation   validation_errors
    uses_autograd               forbidden_source guard on every case
"""

import warnings

import numpy as np
import torch
import torch.nn.functional as F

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
    check.that(
        isinstance(arr, np.ndarray) and arr.dtype == np.float64,
        f"{label}: expected float64 ndarray, got {type(arr).__name__} "
        f"(dtype={getattr(arr, 'dtype', None)})",
    )
    check.shape(arr, shape, label=label)


@case("worked example: (2, 3) logits, softmax, log_softmax, loss, and dlogits", public=True)
def worked_example(ctx):
    bp = ctx.solution
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    targets = np.array([2, 0], dtype=np.int64)

    p = bp.softmax(logits)
    lp = bp.log_softmax(logits)
    _check_f64(p, logits.shape, "softmax")
    _check_f64(lp, logits.shape, "log_softmax")

    loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
    check.that(
        isinstance(loss, float),
        f"softmax_cross_entropy_forward loss: expected Python float, got {type(loss).__name__}",
    )
    dlogits = bp.softmax_cross_entropy_backward(cache)
    _check_f64(dlogits, logits.shape, "softmax_cross_entropy_backward dlogits")

    zt = _torch_f64(logits, True)
    tt = torch.tensor(targets, dtype=torch.long)
    check.allclose(p, torch.softmax(zt, dim=-1).detach().numpy(), rtol=RTOL, atol=ATOL, label="softmax")
    check.allclose(
        lp, torch.log_softmax(zt, dim=-1).detach().numpy(), rtol=RTOL, atol=ATOL, label="log_softmax"
    )

    loss_t = F.cross_entropy(zt, tt, reduction="mean")
    loss_t.backward()
    check.allclose(np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label="loss")
    check.allclose(dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL, label="dlogits vs torch")

    _check_numeric(
        lambda z: bp.softmax_cross_entropy_forward(z, targets)[0],
        logits,
        dlogits,
        "worked example numeric dlogits",
    )


@case("1-D, 2-D, and 3-D leading shapes with unit and scaled dloss", public=True)
def shapes_1d_2d_3d_and_dloss(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for shape in [(6,), (1, 5), (4, 7), (2, 3, 5)]:
        logits = rng.normal(scale=2.0, size=shape).astype(np.float64)
        vocab = shape[-1]
        targets = rng.integers(0, vocab, size=shape[:-1], dtype=np.int64)

        loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
        dlogits_raw = bp.softmax_cross_entropy_backward(cache)
        _check_f64(dlogits_raw, shape, f"dlogits shape {shape}")
        dlogits = dlogits_raw.copy()

        # Row sum of (p - onehot) * dloss / N must be 0
        row_sums = np.sum(dlogits, axis=-1)
        check.allclose(
            row_sums,
            np.zeros_like(row_sums),
            rtol=1e-10,
            atol=1e-12,
            label=f"dlogits row sums shape {shape}",
        )

        # Scaled, zero, and negative upstream dloss
        dlogits_scaled = bp.softmax_cross_entropy_backward(cache, dloss=2.5)
        check.allclose(
            dlogits_scaled,
            2.5 * dlogits,
            rtol=RTOL,
            atol=ATOL,
            label=f"dlogits scaled by dloss=2.5 shape {shape}",
        )
        dlogits_zero = bp.softmax_cross_entropy_backward(cache, dloss=0.0)
        _check_f64(dlogits_zero, shape, f"dlogits dloss=0.0 shape {shape}")
        check.allclose(
            dlogits_zero,
            np.zeros(shape, dtype=np.float64),
            rtol=RTOL,
            atol=ATOL,
            label=f"dlogits with dloss=0.0 shape {shape}",
        )
        dlogits_neg = bp.softmax_cross_entropy_backward(cache, dloss=-2.5)
        _check_f64(dlogits_neg, shape, f"dlogits dloss=-2.5 shape {shape}")
        check.allclose(
            dlogits_neg,
            -2.5 * dlogits,
            rtol=RTOL,
            atol=ATOL,
            label=f"dlogits with dloss=-2.5 shape {shape}",
        )

        # Central differences
        _check_numeric(
            lambda z, targets=targets: bp.softmax_cross_entropy_forward(z, targets)[0],
            logits,
            dlogits,
            f"numeric dlogits shape {shape}",
        )

        # PyTorch float64 oracle
        zt = _torch_f64(logits, True)
        tt = torch.tensor(targets, dtype=torch.long)
        loss_t = F.cross_entropy(zt.reshape(-1, vocab), tt.reshape(-1), reduction="mean")
        loss_t.backward()
        check.allclose(
            np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label=f"loss {shape}"
        )
        check.allclose(
            dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL, label=f"dlogits vs torch {shape}"
        )


@case("extreme logits up to +-10000 and wide gaps stay finite with no warnings", public=True)
def extreme_logits_stability(ctx):
    bp = ctx.solution
    logits = np.array(
        [
            [10000.0, 9999.0, -10000.0],
            [-10000.0, -9999.5, -10000.5],
            [1000.0, 999.0, -1000.0],
            [0.0, -1000.0, -500.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([2, 0, 2, 1], dtype=np.int64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = bp.softmax(logits)
        lp = bp.log_softmax(logits)
        loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
        dlogits = bp.softmax_cross_entropy_backward(cache)

    check.finite(p, label="softmax extreme logits")
    check.finite(lp, label="log_softmax extreme logits (avoid log(softmax) underflow to -inf)")
    check.that(np.isfinite(loss), f"loss on extreme logits must be finite, got {loss!r}")
    check.finite(dlogits, label="dlogits extreme logits")

    zt = _torch_f64(logits, True)
    tt = torch.tensor(targets, dtype=torch.long)
    check.allclose(
        p, torch.softmax(zt, dim=-1).detach().numpy(), rtol=RTOL, atol=ATOL, label="extreme softmax"
    )
    check.allclose(
        lp,
        torch.log_softmax(zt, dim=-1).detach().numpy(),
        rtol=RTOL,
        atol=ATOL,
        label="extreme log_softmax",
    )
    loss_t = F.cross_entropy(zt, tt, reduction="mean")
    loss_t.backward()
    check.allclose(np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label="extreme loss")
    check.allclose(dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL, label="extreme dlogits")


@case("calling softmax_cross_entropy_backward twice does not mutate cache", public=True)
def cache_reusability(ctx):
    bp = ctx.solution
    logits = ctx.rng.normal(scale=1.5, size=(3, 5)).astype(np.float64)
    targets = np.array([1, 4, 0], dtype=np.int64)

    _, cache = bp.softmax_cross_entropy_forward(logits, targets)
    g1_raw = bp.softmax_cross_entropy_backward(cache, dloss=1.0)
    _check_f64(g1_raw, logits.shape, "first backward call")
    g1 = g1_raw.copy()
    g2 = bp.softmax_cross_entropy_backward(cache, dloss=1.0)
    g3 = bp.softmax_cross_entropy_backward(cache, dloss=3.0)

    check.allclose(
        g2,
        g1,
        rtol=RTOL,
        atol=ATOL,
        label="second backward call with same cache (do not mutate cached probs in place)",
    )
    check.allclose(
        g3,
        3.0 * g1,
        rtol=RTOL,
        atol=ATOL,
        label="third backward call with dloss=3.0 on same cache",
    )


@case("ValueError on 0-d/empty logits, non-integer/out-of-range targets, or bad shapes", public=True)
def validation_errors(ctx):
    bp = ctx.solution
    check.raises(ValueError, bp.softmax, np.array(1.0), label="softmax 0-d")
    check.raises(ValueError, bp.softmax, np.zeros((2, 0)), label="softmax empty last axis")
    check.raises(ValueError, bp.log_softmax, np.array(1.0), label="log_softmax 0-d")
    check.raises(ValueError, bp.log_softmax, np.zeros((2, 0)), label="log_softmax empty last axis")

    # Cross-entropy forward errors
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.array(1.0),
        np.array(0),
        label="xent 0-d logits",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.zeros((2, 0)),
        np.array([0, 0]),
        label="xent empty vocab",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.zeros((0, 4)),
        np.zeros((0,), dtype=np.int64),
        label="xent empty targets",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.ones((2, 4)),
        np.array([0, 4]),
        label="xent target >= V",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.ones((2, 4)),
        np.array([-1, 0]),
        label="xent negative target",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.ones((2, 4)),
        np.array([0.0, 1.0]),
        label="xent float targets",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.ones((2, 4)),
        np.array([True, False]),
        label="xent bool targets",
    )
    check.raises(
        ValueError,
        bp.softmax_cross_entropy_forward,
        np.ones((2, 4)),
        np.array([[0], [1]]),
        label="xent mismatched target shape",
    )


@case("float32/list logits promote to float64 and int32/uint8 targets are accepted")
def dtypes_and_arraylike_inputs(ctx):
    bp = ctx.solution
    logits_list = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
    logits_f64 = np.array(logits_list, dtype=np.float64)
    logits_f32 = logits_f64.astype(np.float32)
    targets_i64 = np.array([2, 0], dtype=np.int64)

    zt = _torch_f64(logits_f64, True)
    tt = torch.tensor(targets_i64, dtype=torch.long)
    p_ref = torch.softmax(zt, dim=-1).detach().numpy()
    lp_ref = torch.log_softmax(zt, dim=-1).detach().numpy()
    loss_t = F.cross_entropy(zt, tt, reduction="mean")
    loss_t.backward()
    loss_ref = loss_t.item()
    dlogits_ref = zt.grad.numpy()

    for tag, z_in in [("float32 logits", logits_f32), ("Python list logits", logits_list)]:
        p = bp.softmax(z_in)
        lp = bp.log_softmax(z_in)
        _check_f64(p, (2, 3), f"softmax ({tag})")
        _check_f64(lp, (2, 3), f"log_softmax ({tag})")
        check.allclose(p, p_ref, rtol=RTOL, atol=ATOL, label=f"softmax ({tag})")
        check.allclose(lp, lp_ref, rtol=RTOL, atol=ATOL, label=f"log_softmax ({tag})")

        loss, cache = bp.softmax_cross_entropy_forward(z_in, targets_i64)
        check.that(isinstance(loss, float), f"loss ({tag}): expected Python float, got {loss!r}")
        dlogits = bp.softmax_cross_entropy_backward(cache)
        _check_f64(dlogits, (2, 3), f"dlogits ({tag})")
        check.allclose(
            np.array(loss), np.array(loss_ref), rtol=RTOL, atol=ATOL, label=f"loss ({tag})"
        )
        check.allclose(dlogits, dlogits_ref, rtol=RTOL, atol=ATOL, label=f"dlogits ({tag})")

    for dtype in (np.int32, np.uint8):
        targets_int = np.array([2, 0], dtype=dtype)
        loss, cache = bp.softmax_cross_entropy_forward(logits_f64, targets_int)
        dlogits = bp.softmax_cross_entropy_backward(cache)
        _check_f64(dlogits, (2, 3), f"dlogits ({dtype.__name__} targets)")
        check.allclose(
            np.array(loss),
            np.array(loss_ref),
            rtol=RTOL,
            atol=ATOL,
            label=f"loss ({dtype.__name__} targets)",
        )
        check.allclose(
            dlogits, dlogits_ref, rtol=RTOL, atol=ATOL, label=f"dlogits ({dtype.__name__} targets)"
        )


@case("shift invariance and probability identities across 1-D, 2-D, and 3-D shapes")
def shift_invariance_and_softmax_properties(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for shape in [(5,), (3, 7), (2, 4, 6)]:
        z = rng.normal(scale=3.0, size=shape).astype(np.float64)
        p = bp.softmax(z)
        lp = bp.log_softmax(z)

        check.allclose(
            np.sum(p, axis=-1),
            np.ones(shape[:-1]),
            rtol=RTOL,
            atol=ATOL,
            label=f"softmax sums to 1 shape {shape}",
        )
        check.allclose(
            np.exp(lp), p, rtol=RTOL, atol=ATOL, label=f"exp(log_softmax) == softmax shape {shape}"
        )
        check.allclose(
            bp.softmax(z + 1000.0), p, rtol=RTOL, atol=ATOL, label=f"softmax shift +1000 {shape}"
        )
        check.allclose(
            bp.log_softmax(z - 1000.0),
            lp,
            rtol=RTOL,
            atol=ATOL,
            label=f"log_softmax shift -1000 {shape}",
        )


@case("random shapes and dloss values match central differences and PyTorch")
def random_xent_vs_torch_and_numeric(ctx):
    bp = ctx.solution
    shape_pool = [(5,), (3, 7), (2, 4, 6), (1, 3, 4)]

    def prop(rng):
        shape = shape_pool[int(rng.integers(0, len(shape_pool)))]
        vocab = shape[-1]
        logits = rng.normal(scale=2.5, size=shape).astype(np.float64)
        targets = rng.integers(0, vocab, size=shape[:-1], dtype=np.int64)
        dloss = float(rng.uniform(0.3, 3.0))

        loss, cache = bp.softmax_cross_entropy_forward(logits, targets)
        dlogits = bp.softmax_cross_entropy_backward(cache, dloss=dloss)

        zt = _torch_f64(logits, True)
        tt = torch.tensor(targets, dtype=torch.long)
        loss_t = F.cross_entropy(zt.reshape(-1, vocab), tt.reshape(-1), reduction="mean")
        (loss_t * dloss).backward()
        check.allclose(
            np.array(loss), np.array(loss_t.item()), rtol=RTOL, atol=ATOL, label="random loss"
        )
        check.allclose(dlogits, zt.grad.numpy(), rtol=RTOL, atol=ATOL, label="random dlogits")

        _check_numeric(
            lambda z: dloss * bp.softmax_cross_entropy_forward(z, targets)[0],
            logits,
            dlogits,
            "random numeric dlogits",
        )

    check.forall(prop, trials=8)
