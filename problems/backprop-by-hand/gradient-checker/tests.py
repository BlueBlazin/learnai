"""Tests for gradient-checker, a lesson of the chain `backprop`.

Judges `numeric_grad`, `rel_error`, and `check_grad` against analytical derivatives,
planted wrong gradients, and `torch.autograd` in float64.

Which case is written for which mutant:
    one_sided_diff           worked_example, central_beats_one_sided
    missing_factor_two       worked_example, oracle_accepts_correct_derivatives
    mutates_input            shapes_and_immutability
    ignores_eps_on_zero      rel_error_behavior
    l2_norm_rel_error        rel_error_behavior
    asymmetric_denominator   rel_error_behavior
    missing_h_validation     empty_and_validation_errors
    uses_autograd            forbidden_source guard on every case
"""

import numpy as np
import torch

from learnai.judge import case, check


def _f_cubic(z):
    return float(np.sum(z**3))


@case("worked example: cubic gradient and planted factor-of-2 bug", public=True)
def worked_example(ctx):
    bp = ctx.solution
    x = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    x_orig = x.copy()
    analytic = 3.0 * x**2

    num = bp.numeric_grad(_f_cubic, x, h=1e-5)
    check.that(
        isinstance(num, np.ndarray) and num.dtype == np.float64,
        f"numeric_grad: expected float64 ndarray, got {type(num).__name__} "
        f"(dtype={getattr(num, 'dtype', None)}); numeric_grad must return a float64 ndarray",
    )
    check.shape(num, x.shape, label="numeric_grad")
    check.that(
        np.array_equal(x, x_orig),
        "numeric_grad mutated caller's x; convert x to a new float64 copy before perturbing",
    )
    check.allclose(num, analytic, rtol=1e-8, atol=1e-9, label="numeric_grad(sum(x^3))")

    ok, err = bp.check_grad(_f_cubic, x, analytic, h=1e-5, tol=1e-6)
    check.that(
        isinstance(ok, bool) and ok is True,
        f"check_grad rejected the exact derivative of sum(x^3): got ({ok!r}, {err!r}); "
        "central difference at h=1e-5 should have relative error ~1.8e-11 <= 1e-6",
    )
    check.that(
        isinstance(err, float) and err < 1e-8,
        f"check_grad error too large for central difference: got {err:.3e}, expected < 1e-8; "
        "one-sided difference gives ~5e-6 on sum(x^3) while central difference gives ~1.8e-11",
    )

    bad_ok, bad_err = bp.check_grad(_f_cubic, x, 2.0 * x**2, h=1e-5, tol=1e-6)
    check.that(
        bad_ok is False,
        f"check_grad accepted wrong gradient 2*x^2: got ({bad_ok!r}, {bad_err!r}); "
        "relative error should be ~0.3333 > 1e-6",
    )
    check.allclose(
        np.array(bad_err), np.array(1.0 / 3.0), rtol=1e-5, atol=1e-7, label="rel_error(2*x^2)"
    )


@case("numeric_grad preserves caller x across 0-d, 1-d, 2-d, 3-d, and int inputs", public=True)
def shapes_and_immutability(ctx):
    bp = ctx.solution
    rng = ctx.rng
    for shape in [(), (4,), (2, 3), (2, 3, 2)]:
        x = rng.normal(size=shape).astype(np.float64)
        x_orig = x.copy()
        w = rng.normal(size=shape).astype(np.float64)

        def f(z, w=w):
            return float(np.sum(np.sin(z) * w + 0.5 * z**2))

        analytic = np.cos(x) * w + x
        num = bp.numeric_grad(f, x, h=1e-5)
        check.that(
            isinstance(num, np.ndarray) and num.dtype == np.float64,
            f"numeric_grad on shape {shape}: expected float64 ndarray, got {type(num).__name__} "
            f"(dtype={getattr(num, 'dtype', None)})",
        )
        check.shape(num, x.shape, label=f"numeric_grad shape {shape}")
        check.that(
            np.array_equal(x, x_orig),
            f"numeric_grad mutated caller array of shape {shape}; copy x before perturbing",
        )
        check.allclose(num, analytic, rtol=1e-8, atol=1e-9, label=f"numeric_grad shape {shape}")

    # Integer array input must be cast to float64 without mutating caller's int64 array
    x_int = np.array([[1, -2, 3], [0, 2, -1]], dtype=np.int64)
    x_int_orig = x_int.copy()
    num_int = bp.numeric_grad(_f_cubic, x_int, h=1e-5)
    check.that(
        num_int.dtype == np.float64,
        f"numeric_grad on int64 input: expected float64 output, got {num_int.dtype}",
    )
    check.that(
        np.array_equal(x_int, x_int_orig),
        "numeric_grad mutated caller's int64 array",
    )
    check.allclose(
        num_int, 3.0 * x_int.astype(np.float64) ** 2, rtol=1e-8, atol=1e-9, label="int64 input"
    )


@case("rel_error uses global L-infinity norm, handles zeros and empty arrays", public=True)
def rel_error_behavior(ctx):
    bp = ctx.solution
    a = np.array([1.0, -2.0, 0.0], dtype=np.float64)
    b = np.array([1.25, -2.0, 0.0], dtype=np.float64)

    e_same = bp.rel_error(a, a)
    check.that(
        isinstance(e_same, float) and e_same == 0.0,
        f"rel_error(a, a): expected Python float 0.0, got {e_same!r}",
    )

    e_ab = bp.rel_error(a, b)
    check.allclose(
        np.array(e_ab),
        np.array(0.25 / 2.0),
        rtol=1e-10,
        atol=1e-12,
        label="rel_error([1,-2,0], [1.25,-2,0]) (L-infinity max|a-n|/max(|a|,|n|,eps) = 0.25/2.0)",
    )

    # Symmetry in denominator: analytic all zero, numeric nonzero -> 2.0 / 2.0 = 1.0
    zeros = np.zeros((2, 3), dtype=np.float64)
    nonzero = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    e_sym = bp.rel_error(zeros, nonzero)
    check.allclose(
        np.array(e_sym),
        np.array(1.0),
        rtol=1e-10,
        atol=1e-12,
        label="rel_error(zeros, nonzero): denominator must include max(|numeric|)",
    )

    # All-zero arrays must use eps and return 0.0, never NaN
    e_zero = bp.rel_error(zeros, zeros, eps=1e-8)
    check.that(
        np.isfinite(e_zero) and e_zero == 0.0,
        f"rel_error(zeros, zeros): expected 0.0 using eps denominator, got {e_zero!r}",
    )

    # Tiny arrays below eps scale by eps
    tiny_a = np.array([1e-10, 0.0], dtype=np.float64)
    tiny_n = np.array([2e-10, 0.0], dtype=np.float64)
    check.allclose(
        np.array(bp.rel_error(tiny_a, tiny_n, eps=1e-8)),
        np.array(1e-10 / 1e-8),
        rtol=1e-10,
        atol=1e-12,
        label="rel_error below eps uses eps in denominator",
    )

    # Empty array returns 0.0
    empty = np.zeros((0, 2), dtype=np.float64)
    e_empty = bp.rel_error(empty, empty)
    check.that(
        isinstance(e_empty, float) and e_empty == 0.0,
        f"rel_error on empty (0, 2) arrays: expected 0.0, got {e_empty!r}",
    )


@case("check_grad accepts exact derivatives: quadratic, matmul, tanh, logsumexp", public=True)
def oracle_accepts_correct_derivatives(ctx):
    bp = ctx.solution
    rng = ctx.rng

    # 1. Quadratic: x^T A x -> (A + A^T) x
    x_q = rng.normal(size=(5,))
    A = rng.normal(size=(5, 5))
    ok, err = bp.check_grad(lambda z: float(z @ A @ z), x_q, (A + A.T) @ x_q)
    check.that(ok is True and err < 1e-8, f"quadratic: expected accept with err<1e-8, got ({ok}, {err:.3e})")

    # 2. Matmul: sum((X @ W) * U) -> U @ W.T
    X = rng.normal(size=(3, 4))
    W = rng.normal(size=(4, 5))
    U = rng.normal(size=(3, 5))
    ok, err = bp.check_grad(lambda z: float(np.sum((z @ W) * U)), X, U @ W.T)
    check.that(ok is True and err < 1e-8, f"matmul: expected accept with err<1e-8, got ({ok}, {err:.3e})")

    # 3. Tanh: sum(tanh(Z) * V) -> (1 - tanh(Z)^2) * V
    Z = rng.normal(scale=0.8, size=(2, 4))
    V = rng.normal(size=(2, 4))
    ok, err = bp.check_grad(lambda z: float(np.sum(np.tanh(z) * V)), Z, (1.0 - np.tanh(Z) ** 2) * V)
    check.that(ok is True and err < 1e-8, f"tanh: expected accept with err<1e-8, got ({ok}, {err:.3e})")

    # 4. Logsumexp: log(sum(exp(v))) -> softmax(v)
    v = rng.normal(size=(6,))
    v_shift = v - np.max(v)
    sm = np.exp(v_shift) / np.sum(np.exp(v_shift))

    def lse(z):
        m = np.max(z)
        return float(m + np.log(np.sum(np.exp(z - m))))

    ok, err = bp.check_grad(lse, v, sm)
    check.that(ok is True and err < 1e-8, f"logsumexp: expected accept with err<1e-8, got ({ok}, {err:.3e})")


@case("check_grad rejects planted bugs: sign flip, scale, single entry, NaN", public=True)
def oracle_rejects_planted_bugs(ctx):
    bp = ctx.solution
    rng = ctx.rng
    X = rng.normal(size=(3, 4))
    A = rng.normal(size=(4, 5))

    def f(z):
        return float(np.sum((z @ A) ** 2))

    good = 2.0 * (X @ A) @ A.T
    ok_good, err_good = bp.check_grad(f, X, good, h=1e-5, tol=1e-6)
    check.that(ok_good is True, f"exact gradient must pass, got ({ok_good}, {err_good:.3e})")

    one_bad = good.copy()
    one_bad[1, 2] += 1e-3

    bugs = [
        ("sign flip", -good),
        ("factor of 2", 2.0 * good),
        ("missing factor of 2", 0.5 * good),
        ("one corrupted entry (+1e-3)", one_bad),
        ("all NaN", np.full_like(good, np.nan)),
    ]
    for name, bad_grad in bugs:
        ok, err = bp.check_grad(f, X, bad_grad, h=1e-5, tol=1e-6)
        check.that(
            ok is False,
            f"check_grad accepted planted bug ({name}): got ({ok!r}, {err!r})",
        )


@case("central difference achieves O(h^2) accuracy and beats one-sided difference")
def central_beats_one_sided(ctx):
    bp = ctx.solution
    x = np.array([2.5, -3.0, 1.5, -0.75], dtype=np.float64)
    analytic = 3.0 * x**2

    # At h=1e-4: central error ~ 1e-9, one-sided error ~ 3e-4.
    num_4 = bp.numeric_grad(_f_cubic, x, h=1e-4)
    err_4 = bp.rel_error(analytic, num_4)
    check.that(
        err_4 < 1e-7,
        f"numeric_grad on sum(x^3) at h=1e-4 gave rel_error={err_4:.3e}, expected < 1e-7; "
        "central difference has O(h^2) truncation error (~4e-10) while one-sided has O(h) (~3e-4)",
    )

    ok, err_5 = bp.check_grad(_f_cubic, x, analytic, h=1e-5, tol=1e-7)
    check.that(
        ok is True and err_5 < 1e-9,
        f"check_grad on sum(x^3) at h=1e-5 gave ({ok}, {err_5:.3e}), expected (True, < 1e-9)",
    )


@case("empty arrays and ValueError on invalid h, eps, or mismatched shapes")
def empty_and_validation_errors(ctx):
    bp = ctx.solution
    empty = np.zeros((0, 3), dtype=np.float64)
    called = []

    def fail_if_called(z):
        called.append(z)
        return 0.0

    g_empty = bp.numeric_grad(fail_if_called, empty)
    check.that(
        isinstance(g_empty, np.ndarray) and g_empty.dtype == np.float64,
        f"numeric_grad on empty array: expected float64 ndarray, got {type(g_empty).__name__}",
    )
    check.shape(g_empty, (0, 3), label="numeric_grad on empty array")
    check.that(len(called) == 0, "numeric_grad on an empty array should not call f")

    x = np.ones((2, 3), dtype=np.float64)
    check.raises(ValueError, bp.numeric_grad, _f_cubic, x, 0.0, label="numeric_grad(h=0)")
    check.raises(ValueError, bp.numeric_grad, _f_cubic, x, -1e-5, label="numeric_grad(h<0)")
    check.raises(ValueError, bp.rel_error, x, x.T, label="rel_error(shape mismatch)")
    check.raises(ValueError, bp.rel_error, x, x, 0.0, label="rel_error(eps=0)")
    check.raises(ValueError, bp.rel_error, x, x, -1e-8, label="rel_error(eps<0)")
    check.raises(
        ValueError, bp.check_grad, _f_cubic, x, np.ones((3, 2)), label="check_grad(shape mismatch)"
    )
    check.raises(
        ValueError, bp.check_grad, _f_cubic, x, np.ones((2, 3)), 0.0, label="check_grad(h=0)"
    )
    check.raises(
        ValueError,
        bp.check_grad,
        _f_cubic,
        x,
        np.ones((2, 3)),
        1e-5,
        1e-6,
        0.0,
        label="check_grad(eps=0)",
    )


@case("random smooth functions match torch.autograd in float64")
def random_functions_vs_torch(ctx):
    bp = ctx.solution
    shapes = [(4,), (2, 3), (3, 2, 2)]

    def prop(rng):
        shape = shapes[int(rng.integers(0, len(shapes)))]
        x = rng.normal(scale=0.9, size=shape).astype(np.float64)
        w = rng.normal(scale=0.9, size=shape).astype(np.float64)

        def f_np(z):
            return float(np.sum(np.sin(z) * w + 0.25 * z**3 - 0.5 * np.tanh(z)))

        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(w, dtype=torch.float64)
        loss = (torch.sin(xt) * wt + 0.25 * xt**3 - 0.5 * torch.tanh(xt)).sum()
        loss.backward()
        grad_t = xt.grad.numpy()

        num = bp.numeric_grad(f_np, x, h=1e-5)
        check.allclose(num, grad_t, rtol=1e-8, atol=1e-9, label=f"numeric_grad shape {shape}")

        ok, err = bp.check_grad(f_np, x, grad_t, h=1e-5, tol=1e-6)
        check.that(
            ok is True and err < 1e-8,
            f"check_grad against torch.autograd on shape {shape}: got ({ok}, {err:.3e})",
        )

    check.forall(prop, trials=8)
