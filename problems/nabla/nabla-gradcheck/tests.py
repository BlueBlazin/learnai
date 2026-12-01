"""Tests for nabla-gradcheck, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _make_custom_binary_op(nb, node_cls):
    """Build a binary nabla function attaching ``node_cls(a, b)`` on forward a * b."""

    def op(a, b):
        out = a.data * b.data
        if nb._grad_enabled and (a.requires_grad or b.requires_grad):
            return nb.Tensor(out, requires_grad=True, grad_fn=node_cls(a, b))
        return nb.Tensor(out, requires_grad=False)

    return op


def _make_broken_mul_node(nb, apply_fn):
    """Create a Node subclass for a * b with a custom planted apply_fn(a, b, grad)."""

    class PlantedNode(nb.Node):
        def __init__(self, a, b):
            super().__init__(
                next_edges=(nb._make_edge(a), nb._make_edge(b)),
                input_metadata=(
                    nb.InputMetadata(a.shape, a.dtype, a.device),
                    nb.InputMetadata(b.shape, b.dtype, b.device),
                ),
            )
            self.save_for_backward(a, b)

        def apply(self, grad):
            a, b = self.saved_tensors
            return apply_fn(a, b, grad)

    return PlantedNode


@case("worked example: scalar numerical_grad and vector gradcheck without mutating inputs", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. Scalar numerical_grad: f(a, b) = a^2 * b + b at (2.0, 3.0) -> (12.0, 5.0).
    a = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(3.0, dtype=dd.float64, requires_grad=True)
    ng = nb.numerical_grad(lambda u, v: u * u * v + v, (a, b), eps=1e-6)
    check.that(
        isinstance(ng, tuple) and len(ng) == 2,
        f"numerical_grad must return a 2-tuple matching inputs, got {type(ng).__name__}",
    )
    check.that(
        isinstance(ng[0], dd.Tensor) and isinstance(ng[1], dd.Tensor),
        "numerical_grad entries for requires_grad=True inputs must be dyad.Tensor instances",
    )
    check.allclose(
        np.asarray(ng[0].tolist(), dtype=np.float64),
        np.asarray(12.0, dtype=np.float64),
        rtol=1e-7,
        atol=1e-7,
        label="numerical_grad df/da for a^2*b + b",
    )
    check.allclose(
        np.asarray(ng[1].tolist(), dtype=np.float64),
        np.asarray(5.0, dtype=np.float64),
        rtol=1e-7,
        atol=1e-7,
        label="numerical_grad df/db for a^2*b + b",
    )
    check.equal(a.tolist(), 2.0, label="numerical_grad must not mutate input a.data")
    check.equal(b.tolist(), 3.0, label="numerical_grad must not mutate input b.data")

    # 2. Vector gradcheck: g(x, y) = x * y + x * x at ([2.0, -1.0], [0.5, 3.0]).
    x = nb.tensor([2.0, -1.0], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([0.5, 3.0], dtype=dd.float64, requires_grad=True)
    ok = nb.gradcheck(lambda u, v: u * v + u * u, (x, y))
    check.that(ok is True, f"gradcheck on valid vector op must return True, got {ok!r}")
    check.equal(x.tolist(), [2.0, -1.0], label="gradcheck must not mutate x.data")
    check.equal(y.tolist(), [0.5, 3.0], label="gradcheck must not mutate y.data")
    check.that(x.grad is None and y.grad is None, "gradcheck must not populate caller .grad")


@case("gradcheck accepts multi-input, non-scalar, tuple-output, single-input, and non-contiguous cases", public=True)
def valid_multi_input_and_non_scalar(ctx):
    nb = ctx.solution

    # Non-square (2, 3) multi-input and non-scalar output.
    a = nb.tensor([[1.2, -0.5, 0.8], [0.7, 2.1, -1.3]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[0.3, 1.4, -0.6], [-1.1, 0.8, 0.5]], dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda u, v: (u * v + u * u) * (v + 1.5), (a, b)) is True,
        "gradcheck must accept a valid (2, 3) polynomial of two inputs",
    )

    # Tuple of outputs (including a non-Tensor element and non-floating-point Tensor outputs skipped cleanly).
    # Catches skips_float_output_check (at u == 0.0, (u.data > 0.0) jumps across eps).
    check.that(
        nb.gradcheck(
            lambda u, v: (
                u * v,
                u + v * 2.0,
                "meta",
                nb.Tensor(dd.tensor([1, 2], dtype=dd.int64), requires_grad=False),
            ),
            (a, b),
        )
        is True,
        "gradcheck must accept a tuple of multiple Tensor outputs and skip non-Tensor and int outputs",
    )
    z = nb.tensor([0.0, 1.5], dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(
            lambda u: (u * u, nb.Tensor(u.data > 0.0, requires_grad=False)),
            z,
        )
        is True,
        "gradcheck must skip bool Tensor outputs even when inputs sit at the threshold",
    )

    # 1-D single-element shape (1,) output in numerical_grad (catches rejects_1d_single_elem).
    s1 = nb.tensor([2.5], dtype=dd.float64, requires_grad=True)
    (ng1,) = nb.numerical_grad(lambda u: u * u, s1)
    check.allclose(
        np.asarray(ng1.tolist(), dtype=np.float64),
        np.asarray([5.0], dtype=np.float64),
        rtol=1e-7,
        atol=1e-7,
        label="numerical_grad on 1-D shape (1,) single-element output",
    )

    # Single-Tensor input (not wrapped in a tuple) + non-contiguous permuted view.
    nc_data = dd.tensor([[1.0, -2.0, 0.5], [1.5, 0.25, -0.75]], dtype=dd.float64).permute(1, 0)
    nc = nb.Tensor(nc_data, requires_grad=True)
    check.that(
        nb.gradcheck(lambda u: u * u + u * 3.0, nc) is True,
        "gradcheck must accept a single non-contiguous Tensor input",
    )

    # Non-Tensor extra argument in inputs tuple.
    check.that(
        nb.gradcheck(lambda u, scale: u * u * scale + u, (a, 2.5)) is True,
        "gradcheck must pass non-Tensor arguments through without differentiating them",
    )


@case("gradcheck rejects planted wrong backward nodes (factor, sign, swap, 2nd input, missing grad_fn)", public=True)
def rejects_planted_wrong_backwards(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.5, -2.0, 0.6], [0.9, 1.2, -0.4]], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([[0.7, 1.3, -1.1], [2.2, -0.5, 0.8]], dtype=dd.float64, requires_grad=True)

    planted = [
        ("wrong factor (2x on input 0)", lambda a, b, g: (g * b * 2.0, g * a)),
        ("wrong sign (-g * b on input 0)", lambda a, b, g: (g * b * -1.0, g * a)),
        ("swapped inputs (g * a, g * b)", lambda a, b, g: (g * a, g * b)),
        # Catches checks_only_first_input: input 0 is exact, input 1 is wrong.
        ("wrong gradient on second input only", lambda a, b, g: (g * b, g * a * 3.0)),
    ]
    for desc, fn in planted:
        op = _make_custom_binary_op(nb, _make_broken_mul_node(nb, fn))
        res = nb.gradcheck(op, (x, y), raise_exception=False)
        check.that(
            res is False,
            f"gradcheck(raise_exception=False) must return False for {desc}, got {res!r}",
        )
        check.raises(
            AssertionError,
            lambda _op=op: nb.gradcheck(_op, (x, y), raise_exception=True),
            label=f"gradcheck(raise_exception=True) on {desc}",
        )

    # Missing grad_fn / broken branch: output depends on x, y but attaches no grad_fn.
    def dropped_graph_op(a, b):
        return nb.Tensor(a.data * b.data, requires_grad=False)

    check.that(
        nb.gradcheck(dropped_graph_op, (x, y), raise_exception=False) is False,
        "gradcheck must reject an operation that omits grad_fn on a non-constant output",
    )
    check.raises(
        AssertionError,
        lambda: nb.gradcheck(dropped_graph_op, (x, y), raise_exception=True),
        label="gradcheck on dropped grad_fn",
    )

    # Tuple output where output 0 is valid and output 1 has a broken backward (catches checks_only_first_output).
    broken_second = _make_custom_binary_op(nb, _make_broken_mul_node(nb, lambda a, b, g: (g * b * 2.0, g * a)))
    check.that(
        nb.gradcheck(lambda u, v: (u * v, broken_second(u, v)), (x, y), raise_exception=False) is False,
        "gradcheck must inspect every floating-point output in a tuple, not only output 0",
    )
    check.raises(
        AssertionError,
        lambda: nb.gradcheck(lambda u, v: (u * v, broken_second(u, v)), (x, y), raise_exception=True),
        label="gradcheck on tuple with broken second output",
    )


@case("mixed requires_grad=False, all non-grad inputs, unused inputs, and constant outputs", public=True)
def mixed_and_no_requires_grad(ctx):
    nb = ctx.solution

    # Mixed requires_grad in numerical_grad.
    a = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(4.0, dtype=dd.float64, requires_grad=False)
    c = nb.tensor(-2.0, dtype=dd.float64, requires_grad=True)
    ng = nb.numerical_grad(lambda u, v, w: u * v + v * w, (a, b, c))
    check.equal(len(ng), 3, label="numerical_grad tuple length for 3 inputs")
    check.that(ng[1] is None, "numerical_grad must return None for requires_grad=False input")
    check.allclose(
        np.asarray([ng[0].item(), ng[2].item()], dtype=np.float64),
        np.asarray([4.0, 4.0], dtype=np.float64),
        rtol=1e-7,
        atol=1e-7,
        label="numerical_grad on mixed requires_grad inputs",
    )

    # Mixed requires_grad in gradcheck.
    x = nb.tensor([1.0, -2.0, 3.0], dtype=dd.float64, requires_grad=True)
    k = nb.tensor([2.5, 0.5, -1.5], dtype=dd.float64, requires_grad=False)
    check.that(
        nb.gradcheck(lambda u, v: u * v + v, (x, k)) is True,
        "gradcheck must accept mixed requires_grad=(True, False) inputs",
    )

    # No input requires grad: must succeed without crashing.
    p = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=False)
    q = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=False)
    check.that(
        nb.numerical_grad(lambda u, v: u * v, (nb.tensor(2.0, dtype=dd.float64), nb.tensor(3.0, dtype=dd.float64)))
        == (None, None),
        "numerical_grad must return all-None tuple when no input requires grad",
    )
    check.that(
        nb.gradcheck(lambda u, v: u * v, (p, q)) is True,
        "gradcheck must return True when no input requires grad",
    )

    # Unused requires_grad=True input and genuinely constant output.
    unused = nb.tensor([5.0, -1.0, 2.0], dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda u, _w: u * 2.0 + 1.0, (x, unused)) is True,
        "gradcheck must accept an unused requires_grad=True input (zero gradient)",
    )
    check.that(
        nb.gradcheck(lambda _u: nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64), x) is True,
        "gradcheck must accept a genuinely constant output with requires_grad=False",
    )


@case("validation errors: non-positive eps, non-float64 inputs, and non-scalar numerical_grad", public=True)
def validation_errors(ctx):
    nb = ctx.solution
    x64 = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    x32 = nb.tensor([1.0, 2.0], dtype=dd.float32, requires_grad=True)
    vec64 = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)

    check.raises(ValueError, lambda: nb.numerical_grad(lambda u: u * 2.0, x64, eps=0.0), label="eps=0")
    check.raises(ValueError, lambda: nb.numerical_grad(lambda u: u * 2.0, x64, eps=-1e-6), label="eps<0")
    check.raises(ValueError, lambda: nb.gradcheck(lambda u: u * 2.0, x64, eps=0.0), label="gradcheck eps=0")
    # Catches skips_eps_check_when_no_grad.
    x_nograd = nb.tensor(2.0, dtype=dd.float64, requires_grad=False)
    check.raises(
        ValueError,
        lambda: nb.gradcheck(lambda u: u * 2.0, x_nograd, eps=0.0),
        label="gradcheck eps=0 with requires_grad=False input",
    )

    # Catches accepts_float32 mutant.
    check.raises(
        ValueError,
        nb.numerical_grad,
        lambda u: nb.tensor(1.0, dtype=dd.float64),
        x32,
        label="numerical_grad float32 input",
    )
    check.raises(
        ValueError,
        nb.gradcheck,
        lambda u: u * 2.0,
        x32,
        label="gradcheck float32 input",
    )

    # Non-scalar output in numerical_grad must raise ValueError.
    check.raises(
        ValueError,
        nb.numerical_grad,
        lambda u: u * 2.0,
        vec64,
        label="numerical_grad non-scalar output",
    )


@case("central difference achieves O(eps^2) accuracy on curved functions where one-sided fails")
def central_vs_one_sided_accuracy(ctx):
    nb = ctx.solution
    # Catches one_sided_difference and missing_factor_two mutants.
    # f(x) = x^4 at x = 3.0: exact f'(3) = 108.0.
    # At eps = 1e-3: central error is ~1.2e-5; one-sided error is ~5.4e-2 (4,500x larger).
    x = nb.tensor(3.0, dtype=dd.float64, requires_grad=True)
    (g,) = nb.numerical_grad(lambda u: u * u * u * u, x, eps=1e-3)
    check.allclose(
        np.asarray(g.tolist(), dtype=np.float64),
        np.asarray(108.0, dtype=np.float64),
        rtol=1e-5,
        atol=1e-5,
        label="central-difference accuracy on x^4 at eps=1e-3 (one-sided has 0.054 error)",
    )
    check.that(
        nb.gradcheck(lambda u: u * u * u * u, x, eps=1e-3, atol=1e-4, rtol=1e-4) is True,
        "gradcheck at eps=1e-3, atol=1e-4, rtol=1e-4 must pass with central differences",
    )


@case("gradcheck respects explicit atol/rtol tolerances and rejects NaN gradients")
def tolerance_sensitivity(ctx):
    nb = ctx.solution
    # Catches ignores_tolerance mutant: planted error of 5e-4 on gradient of magnitude 1.0.
    x = nb.tensor([1.0, 2.0, -1.5], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([1.0, 1.0, 1.0], dtype=dd.float64, requires_grad=False)

    slightly_off = _make_custom_binary_op(
        nb,
        _make_broken_mul_node(nb, lambda a, b, g: (g * (b + 5e-4), None)),
    )
    check.that(
        nb.gradcheck(slightly_off, (x, y), atol=1e-3, rtol=1e-3, raise_exception=False) is True,
        "gradcheck must accept a 5e-4 discrepancy when atol=1e-3, rtol=1e-3",
    )
    check.that(
        nb.gradcheck(slightly_off, (x, y), atol=1e-5, rtol=1e-5, raise_exception=False) is False,
        "gradcheck must reject a 5e-4 discrepancy when atol=1e-5, rtol=1e-5",
    )
    check.raises(
        AssertionError,
        lambda: nb.gradcheck(slightly_off, (x, y), atol=1e-5, rtol=1e-5, raise_exception=True),
        label="gradcheck tight tolerance rejection",
    )

    # Asymmetric rtol check: |a - n| <= rtol * |a| but |a - n| > rtol * |n| (catches rtol_uses_analytic_not_numeric).
    # analytic = 1.005, numeric = 1.0, diff = 0.005: rtol * |n| = 0.00499 < 0.005 < 0.00499 * 1.005.
    x1 = nb.tensor([1.0], dtype=dd.float64, requires_grad=True)
    y1 = nb.tensor([1.0], dtype=dd.float64, requires_grad=False)
    asym_op = _make_custom_binary_op(
        nb,
        _make_broken_mul_node(nb, lambda a, b, g: (g * (b + 0.005), None)),
    )
    check.that(
        nb.gradcheck(asym_op, (x1, y1), atol=0.0, rtol=0.00499, raise_exception=False) is False,
        "gradcheck rtol must scale the numeric reference |n|, not the analytic value |a|",
    )
    check.that(
        nb.gradcheck(asym_op, (x1, y1), atol=0.0, rtol=0.00501, raise_exception=False) is True,
        "gradcheck must pass when |a - n| <= rtol * |n| with atol=0.0",
    )

    # NaN in analytical gradient must always be rejected.
    nan_op = _make_custom_binary_op(
        nb,
        _make_broken_mul_node(
            nb,
            lambda a, b, g: (
                nb.Tensor(dd.full(a.shape, float("nan"), dtype=dd.float64), requires_grad=False),
                None,
            ),
        ),
    )
    check.that(
        nb.gradcheck(nan_op, (x, y), raise_exception=False) is False,
        "gradcheck must reject NaN analytical gradients",
    )


@case("gradcheck isolates pre-existing .grad, preserves input data, and handles repeated inputs")
def grad_isolation_and_no_input_mutation(ctx):
    nb = ctx.solution
    # Catches forgets_grad_isolation and mutates_input_in_place mutants.
    raw_x = [[1.2, -0.7, 2.1], [-0.4, 1.8, 0.5]]
    raw_y = [[0.6, 1.1, -0.9], [1.5, -0.3, 2.0]]
    stale_grad = [[99.0, -50.0, 12.0], [7.0, -3.0, 8.0]]

    x = nb.tensor(raw_x, dtype=dd.float64, requires_grad=True)
    y = nb.tensor(raw_y, dtype=dd.float64, requires_grad=True)
    x.grad = nb.tensor(stale_grad, dtype=dd.float64, requires_grad=False)

    ok = nb.gradcheck(lambda u, v: u * v + u * u, (x, y))
    check.that(ok is True, "gradcheck must ignore pre-existing .grad on caller inputs")
    check.equal(x.tolist(), raw_x, label="x.data unchanged after gradcheck")
    check.equal(y.tolist(), raw_y, label="y.data unchanged after gradcheck")
    check.equal(x.grad.tolist(), stale_grad, label="pre-existing x.grad unchanged after gradcheck")
    check.that(y.grad is None, "y.grad must remain None after gradcheck")

    # Same tensor passed in two slots of inputs tuple.
    x_rep = nb.tensor([1.5, -0.8, 2.2], dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(lambda u, v: u * v + u * 2.0, (x_rep, x_rep)) is True,
        "gradcheck must handle the same tensor passed in multiple input positions",
    )


@case("gradcheck catches zero-sum Jacobian corruption that a sum-only checker would miss")
def rejects_zero_sum_jacobian_corruption(ctx):
    nb = ctx.solution

    # Forward computes y = x * 2.0 on shape (2, 3), whose Jacobian is 2*I.
    # Broken backward swaps gradients between positions (0, 0) and (0, 1):
    # for seed = ones(2, 3) (i.e. y.sum()), the sum of swapped gradients is STILL exact [2, 2, ...],
    # so a sum-only checker is fooled; a unit-basis sweep catches it immediately on elem_idx=0!
    class SwappedElemBackward(nb.Node):
        def __init__(self, x):
            super().__init__(
                next_edges=(nb._make_edge(x),),
                input_metadata=(nb.InputMetadata(x.shape, x.dtype, x.device),),
            )

        def apply(self, grad):
            vals = grad.tolist()
            vals[0][0], vals[0][1] = vals[0][1], vals[0][0]
            swapped = nb.tensor(vals, dtype=dd.float64)
            return (swapped * 2.0,)

    def broken_scale(x):
        out = x.data * 2.0
        if nb._grad_enabled and x.requires_grad:
            return nb.Tensor(out, requires_grad=True, grad_fn=SwappedElemBackward(x))
        return nb.Tensor(out, requires_grad=False)

    x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    check.that(
        nb.gradcheck(broken_scale, x, raise_exception=False) is False,
        "gradcheck must check each output element independently, catching zero-sum Jacobian swaps",
    )


@case("seeded random polynomials match torch.autograd numerically and pass gradcheck")
def seeded_random_polynomials_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    for trial in range(5):
        shape = (2, 3) if trial % 2 == 0 else (2, 1, 3)

        def rand_nested(sh):
            if not sh:
                return rng.uniform(-1.5, 1.5)
            return [rand_nested(sh[1:]) for _ in range(sh[0])]

        a_v = rand_nested(shape)
        b_v = rand_nested(shape)
        c1 = rng.uniform(-2.0, 2.0)
        c2 = rng.uniform(-2.0, 2.0)

        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=(trial != 2))

        def poly(u, v, _c1=c1, _c2=c2):
            return (u * v + u * _c1) * (v + _c2) + u * u

        check.that(
            nb.gradcheck(poly, (a, b)) is True,
            f"trial {trial}: gradcheck failed on valid random polynomial",
        )

        # Also compare scalar projection numerical_grad against PyTorch 2.15.
        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=(trial != 2))
        out_t = poly(at, bt)
        seed_flat = [1.0 if i == 0 else 0.0 for i in range(out_t.numel())]
        out_t.backward(torch.tensor(seed_flat, dtype=torch.float64).reshape(shape))

        ng = nb.numerical_grad(
            lambda u, v: nb.Tensor(
                dd.tensor(poly(u, v).data.reshape(-1)[0].item(), dtype=dd.float64)
            ),
            (a, b),
        )
        check.allclose(
            np.asarray(ng[0].tolist(), dtype=np.float64),
            at.grad.detach().cpu().numpy(),
            rtol=1e-7,
            atol=1e-7,
            label=f"trial {trial}: numerical_grad da vs torch.autograd",
        )
        if trial == 2:
            check.that(ng[1] is None, f"trial {trial}: non-grad input must yield None")
        else:
            check.allclose(
                np.asarray(ng[1].tolist(), dtype=np.float64),
                bt.grad.detach().cpu().numpy(),
                rtol=1e-7,
                atol=1e-7,
                label=f"trial {trial}: numerical_grad db vs torch.autograd",
            )
