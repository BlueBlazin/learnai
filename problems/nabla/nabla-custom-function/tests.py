"""Tests for nabla-custom-function, a lesson of the chain `nabla`."""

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
    check.finite(got_arr, label=label)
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
    check.finite(got_arr, label=label)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _rand_nested(rng, shape, lo=-1.5, hi=1.5):
    if not shape:
        return round(rng.uniform(lo, hi), 4)
    return [_rand_nested(rng, shape[1:], lo, hi) for _ in range(shape[0])]


@case("worked example: custom Silu (bare Tensor backward return) and multi-output SumDiff", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. Silu: saves (x, s), returns bare Tensor from backward, verifies _grad_enabled=False in forward.
    # Catches forgets_disable_grad_in_forward, forgets_save_for_backward, forgets_wrap_single_backward_return.
    seen_grad_enabled = []

    class Silu(nb.Function):
        @staticmethod
        def forward(ctx, x):
            seen_grad_enabled.append(nb._grad_enabled)
            s = nb.sigmoid(x)
            check.that(
                s.grad_fn is None and s.requires_grad is False,
                "ops inside Function.forward must run with _grad_enabled=False (got grad_fn on intermediate)",
            )
            ctx.save_for_backward(x, s)
            return nb.Tensor(x.data * s.data)

        @staticmethod
        def backward(ctx, grad_out):
            x, s = ctx.saved_tensors
            return grad_out * (s * (1.0 + x * (1.0 - s)))

    raw = [-1.0, 0.0, 2.0]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    y = Silu.apply(x)
    yt = xt * torch.sigmoid(xt)
    check.equal(seen_grad_enabled, [False], label="_grad_enabled inside forward")
    check.that(isinstance(y.grad_fn, nb.CustomFunctionNode), "Silu.apply must attach CustomFunctionNode")
    _assert_tensor_close(y, yt, "worked Silu forward")
    y.sum().backward()
    yt.sum().backward()
    _assert_grad_close(x.grad, xt.grad, "worked Silu grad")
    check.that(nb.gradcheck(lambda t: Silu.apply(t), x) is True, "gradcheck failed on custom Silu")

    # 2. Multi-output SumDiff: shares one CustomFunctionNode with num_inputs=2, output_nr=(0, 1).
    # Catches breaks_multi_output_slots.
    class SumDiff(nb.Function):
        @staticmethod
        def forward(ctx, a, b):
            return nb.Tensor(a.data + b.data), nb.Tensor(a.data - b.data)

        @staticmethod
        def backward(ctx, g_sum, g_diff):
            ga = (g_sum if g_sum is not None else 0.0) + (g_diff if g_diff is not None else 0.0)
            gb = (g_sum if g_sum is not None else 0.0) - (g_diff if g_diff is not None else 0.0)
            return ga, gb

    a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([3.0, -1.0], dtype=dd.float64, requires_grad=True)
    at = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    bt = torch.tensor([3.0, -1.0], dtype=torch.float64, requires_grad=True)
    s, d = SumDiff.apply(a, b)
    check.that(
        isinstance(s.grad_fn, nb.CustomFunctionNode) and s.grad_fn is d.grad_fn,
        "multi-output Function.apply must attach one shared CustomFunctionNode",
    )
    check.equal((s.output_nr, d.output_nr), (0, 1), label="SumDiff output_nr")
    check.equal(s.grad_fn.num_inputs, 2, label="SumDiff num_inputs")
    ((s * 2.0).sum() + (d * 5.0).sum()).backward()
    (((at + bt) * 2.0).sum() + ((at - bt) * 5.0).sum()).backward()
    _assert_grad_close(a.grad, at.grad, "worked SumDiff a.grad")
    _assert_grad_close(b.grad, bt.grad, "worked SumDiff b.grad")


@case("mixed Tensor and non-Tensor arguments (scalar first), ctx attributes, and partial requires_grad", public=True)
def mixed_args_and_ctx_attrs(ctx):
    nb = ctx.solution

    # Leading non-Tensor arg before Tensor arg catches drops_nontensor_args_from_edges.
    class AffinePow(nb.Function):
        @staticmethod
        def forward(ctx, scale, x, power, bias):
            ctx.save_for_backward(x)
            ctx.scale = scale
            ctx.power = power
            return nb.Tensor(scale * (x.data ** power) + bias.data)

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            gx = grad_out * (ctx.scale * ctx.power * (x ** (ctx.power - 1.0)))
            return None, gx, None, grad_out

    x_r = [[0.6, 1.4, 2.1], [0.9, 1.8, 0.4]]
    b_r = [0.2, -0.5, 1.1]  # broadcast over batch axis: catches skips_sum_to_size_unbroadcast!

    x = nb.tensor(x_r, dtype=dd.float64, requires_grad=True)
    bias = nb.tensor(b_r, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(x_r, dtype=torch.float64, requires_grad=True)
    biast = torch.tensor(b_r, dtype=torch.float64, requires_grad=True)

    y = AffinePow.apply(2.5, x, 3.0, bias)
    yt = 2.5 * (xt ** 3.0) + biast
    _assert_tensor_close(y, yt, "AffinePow forward")
    seed = [[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]]
    y.backward(nb.tensor(seed, dtype=dd.float64))
    yt.backward(torch.tensor(seed, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "AffinePow x.grad")
    _assert_grad_close(bias.grad, biast.grad, "AffinePow broadcast bias.grad")
    check.that(
        nb.gradcheck(lambda u, v: AffinePow.apply(2.5, u, 3.0, v), (x, bias)) is True,
        "gradcheck failed on AffinePow",
    )

    # Mixed requires_grad=False on x, requires_grad=True on bias
    x_ng = nb.tensor(x_r, dtype=dd.float64, requires_grad=False)
    bias2 = nb.tensor(b_r, dtype=dd.float64, requires_grad=True)
    y2 = AffinePow.apply(2.5, x_ng, 3.0, bias2)
    check.that(y2.requires_grad and y2.grad_fn is not None, "output must require grad when any Tensor arg does")
    y2.sum().backward()
    check.that(x_ng.grad is None, "non-grad Tensor input must keep .grad=None")
    _assert_grad_close(bias2.grad, torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64), "mixed bias2.grad")


@case("multi-output partial use, non-floating Tensor output, and non-Tensor passthrough", public=True)
def multi_output_partial_and_non_floating(ctx):
    nb = ctx.solution

    # Returns (float_out, int64_mask_out, python_int_meta).
    # Catches attaches_grad_to_int_output and breaks_multi_output_slots (when only output 1 is used).
    class ClampWithMask(nb.Function):
        @staticmethod
        def forward(ctx, x, lo):
            mask_dd = x.data > lo
            out_dd = dd.where(mask_dd, x.data, dd.full(x.shape, lo, dtype=x.dtype, device=x.device))
            ctx.mask = nb.Tensor(mask_dd.to(x.dtype), requires_grad=False)
            return nb.Tensor(out_dd), nb.Tensor(mask_dd.to(dd.int64)), x.numel()

        @staticmethod
        def backward(ctx, g_out, _g_mask, _g_meta):
            return g_out * ctx.mask, None

    x = nb.tensor([[-1.0, 0.5, 2.0], [0.2, -0.8, 1.5]], dtype=dd.float64, requires_grad=True)
    y, mask_i64, count = ClampWithMask.apply(x, 0.0)
    check.that(y.requires_grad and isinstance(y.grad_fn, nb.CustomFunctionNode), "float output must require grad")
    check.that(
        mask_i64.requires_grad is False and mask_i64.grad_fn is None,
        "non-floating Tensor output (int64) must stay requires_grad=False with grad_fn=None",
    )
    check.equal(count, 6, label="non-Tensor passthrough output")
    y.sum().backward()
    expected_grad = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=torch.float64)
    _assert_grad_close(x.grad, expected_grad, "ClampWithMask x.grad")

    # Partial use of multi-output: ONLY use output 1, leaving output 0 unused (None slot)!
    class ScaleSplit(nb.Function):
        @staticmethod
        def forward(ctx, x):
            return nb.Tensor(x.data * 2.0), nb.Tensor(x.data * 5.0)

        @staticmethod
        def backward(ctx, g0, g1):
            total = None
            if g0 is not None:
                total = g0 * 2.0
            if g1 is not None:
                part = g1 * 5.0
                total = part if total is None else total + part
            return total

    u = nb.tensor([1.0, -2.0, 3.0], dtype=dd.float64, requires_grad=True)
    _out0, out1 = ScaleSplit.apply(u)
    out1.sum().backward()
    _assert_grad_close(u.grad, torch.tensor([5.0, 5.0, 5.0], dtype=torch.float64), "partial output-1 only grad")


@case("forward exception restores _grad_enabled, wrong backward arity raises RuntimeError, and differentiable apply", public=True)
def exception_arity_and_differentiable_apply(ctx):
    nb = ctx.solution

    # 1. Exception in forward must restore _grad_enabled (catches forgets_restore_grad_on_exception).
    class FailingOp(nb.Function):
        @staticmethod
        def forward(ctx, x):
            raise ValueError("intentional failure inside forward")

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out

    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    check.that(nb._grad_enabled is True, "_grad_enabled should start True")
    check.raises(ValueError, FailingOp.apply, x, label="FailingOp.apply")
    check.that(
        nb._grad_enabled is True,
        "_grad_enabled must be restored to True in a finally block when forward raises",
    )
    # Confirm subsequent autograd recording still works after the exception.
    z = x * 3.0
    check.that(z.requires_grad and z.grad_fn is not None, "recording must remain enabled after failed Function.apply")

    # 2. Wrong backward return arity (too few or too many) raises RuntimeError (catches skips_backward_arity_check).
    class BadArity(nb.Function):
        @staticmethod
        def forward(ctx, a, b):
            return nb.Tensor(a.data + b.data)

        @staticmethod
        def backward(ctx, grad_out):
            return (grad_out,)  # only 1 gradient for 2 inputs!

    class BadArityTooMany(nb.Function):
        @staticmethod
        def forward(ctx, a, b):
            return nb.Tensor(a.data + b.data)

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out, grad_out, grad_out  # 3 gradients for 2 inputs!

    a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=True)
    bad_y = BadArity.apply(a, b)
    check.raises(RuntimeError, bad_y.sum().backward, label="BadArity too-few backward mismatch")
    bad_y2 = BadArityTooMany.apply(a, b)
    check.raises(RuntimeError, bad_y2.sum().backward, label="BadArity too-many backward mismatch")

    # 3. Single-input Function whose backward returns bare None must not crash.
    class StopGrad(nb.Function):
        @staticmethod
        def forward(ctx, t):
            return nb.Tensor(t.data * 2.0)

        @staticmethod
        def backward(ctx, grad_out):
            return None

    x_sg = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y_sg = StopGrad.apply(x_sg)
    check.equal(y_sg.grad_fn.apply(nb.ones((2,), dtype=dd.float64)), (None,), label="bare None backward apply")
    y_sg.sum().backward()
    check.that(x_sg.grad is None, "StopGrad returning bare None must leave x.grad as None")

    # 4. Direct CustomFunctionNode.apply must un-broadcast gradients to input shapes.
    class BroadcastAdd(nb.Function):
        @staticmethod
        def forward(ctx, u, v):
            return nb.Tensor(u.data + v.data)

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out, grad_out

    u_bc = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    v_bc = nb.tensor([0.5, -0.5, 1.0], dtype=dd.float64, requires_grad=True)
    y_bc = BroadcastAdd.apply(u_bc, v_bc)
    gu_bc, gv_bc = y_bc.grad_fn.apply(nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64))
    check.equal(gu_bc.shape, (2, 3), label="direct CustomFunctionNode.apply broadcast gu shape")
    check.equal(gv_bc.shape, (3,), label="direct CustomFunctionNode.apply must un-broadcast gv to (3,)")
    _assert_tensor_close(gv_bc, torch.tensor([5.0, 7.0, 9.0], dtype=torch.float64), "direct apply un-broadcast gv")

    # 5. Direct CustomFunctionNode.apply under _grad_enabled=True stays differentiable.
    class SquareOp(nb.Function):
        @staticmethod
        def forward(ctx, t):
            ctx.save_for_backward(t)
            return nb.Tensor(t.data * t.data)

        @staticmethod
        def backward(ctx, grad_out):
            (t,) = ctx.saved_tensors
            return grad_out * (2.0 * t)

    y_sq = SquareOp.apply(x)
    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        g_in = nb.ones((2,), dtype=dd.float64, requires_grad=True)
        (gx,) = y_sq.grad_fn.apply(g_in)
        check.that(
            gx.requires_grad and gx.grad_fn is not None,
            "CustomFunctionNode.apply must preserve differentiability under _grad_enabled=True",
        )
    finally:
        nb._grad_enabled = prev


@case("non-grad inputs and _grad_enabled=False produce non-differentiable outputs")
def non_grad_and_disabled(ctx):
    nb = ctx.solution

    class DoubleOp(nb.Function):
        @staticmethod
        def forward(ctx, x):
            return nb.Tensor(x.data * 2.0), nb.Tensor(x.data * 3.0)

        @staticmethod
        def backward(ctx, g0, g1):
            return g0 * 2.0 + g1 * 3.0

    x_ng = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=False)
    o0, o1 = DoubleOp.apply(x_ng)
    check.that(
        o0.requires_grad is False and o0.grad_fn is None and o1.requires_grad is False and o1.grad_fn is None,
        "Function.apply on non-grad inputs must return requires_grad=False and grad_fn=None",
    )

    class IdentityOp(nb.Function):
        @staticmethod
        def forward(ctx, x):
            return x

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out

    x_g = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        p0, p1 = DoubleOp.apply(x_g)
        check.that(
            p0.requires_grad is False and p0.grad_fn is None and p1.requires_grad is False and p1.grad_fn is None,
            "Function.apply under _grad_enabled=False must return requires_grad=False and grad_fn=None",
        )
        id_out = IdentityOp.apply(x_g)
        check.that(
            id_out.requires_grad is False and id_out.grad_fn is None,
            "Identity Function.apply under _grad_enabled=False must wrap output with requires_grad=False and grad_fn=None",
        )
        check.that(x_g.requires_grad is True, "IdentityOp under _grad_enabled=False must not mutate input requires_grad")
        check.that(nb._grad_enabled is False, "_grad_enabled=False must remain False after Function.apply")
    finally:
        nb._grad_enabled = prev


@case("seeded random compositions of custom Functions pass PyTorch 2.15 and gradcheck")
def seeded_random_custom_function_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    class FusedSwishLinear(nb.Function):
        @staticmethod
        def forward(ctx, x, w, beta):
            s = nb.sigmoid(x * beta)
            sw = x * s
            ctx.save_for_backward(x, w, s)
            ctx.beta = beta
            return nb.Tensor(sw.data @ w.data)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, s = ctx.saved_tensors
            sw = x * s
            dsw = grad_out @ w.mT
            dx = dsw * (s * (1.0 + ctx.beta * x * (1.0 - s)))
            dw = sw.mT @ grad_out
            return dx, dw, None

    x_r = _rand_nested(rng, (2, 3))
    w_r = _rand_nested(rng, (3, 4))
    beta = 1.35
    x = nb.tensor(x_r, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_r, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(x_r, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_r, dtype=torch.float64, requires_grad=True)

    y = FusedSwishLinear.apply(x, w, beta)
    yt = (xt * torch.sigmoid(xt * beta)) @ wt
    _assert_tensor_close(y, yt, "FusedSwishLinear forward")
    seed = _rand_nested(rng, (2, 4))
    y.backward(nb.tensor(seed, dtype=dd.float64))
    yt.backward(torch.tensor(seed, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "FusedSwishLinear x.grad")
    _assert_grad_close(w.grad, wt.grad, "FusedSwishLinear w.grad")
    check.that(
        nb.gradcheck(lambda u, v: FusedSwishLinear.apply(u, v, beta), (x, w)) is True,
        "gradcheck failed on FusedSwishLinear",
    )
