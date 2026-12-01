"""Tests for nabla-first-backward, a lesson of the chain `nabla`."""

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a leaf's nabla.Tensor .grad against a torch.Tensor .grad."""
    check.that(
        got_grad is not None,
        f"{label}: expected a Tensor gradient, got None",
    )
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    check.that(
        got_grad.requires_grad is False and got_grad.grad_fn is None,
        f"{label}: leaf .grad must have requires_grad=False and grad_fn=None after normal backward",
    )
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("worked example: scalar chain z = (x * w) + b", public=True)
def worked_example(ctx):
    nb = ctx.solution
    x = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(-3.0, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    p = x * w
    z = p + b
    z.backward()

    xt = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    zt = (xt * wt) + bt
    zt.backward()

    _assert_grad_close(x.grad, xt.grad, "x.grad")
    _assert_grad_close(w.grad, wt.grad, "w.grad")
    _assert_grad_close(b.grad, bt.grad, "b.grad")
    check.that(p.grad is None, "non-leaf intermediate p.grad must remain None")
    check.that(z.grad is None, "non-leaf output z.grad must remain None")
    check.that(nb._grad_enabled is True, "_grad_enabled must be restored to True after backward")


@case("scalar rule, explicit non-unit gradient, and shape validation", public=True)
def scalar_rule_and_explicit_gradient(ctx):
    nb = ctx.solution
    # Multi-element tensor with distinct axes (2, 3) requires explicit gradient.
    raw = [[1.5, -2.0, 0.5], [3.0, 1.0, -4.0]]
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    y = x * 3.0 + 1.0

    check.raises(RuntimeError, lambda: y.backward(), label="non-scalar backward() without gradient")
    check.raises(
        TypeError,
        lambda: y.backward([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        label="backward() with non-Tensor gradient",
    )
    check.raises(
        RuntimeError,
        lambda: y.backward(nb.ones((3, 2), dtype=dd.float64)),
        label="backward() with shape-mismatched gradient",
    )

    seed_vals = [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]]
    seed = nb.tensor(seed_vals, dtype=dd.float64)
    y.backward(seed)

    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    (xt * 3.0 + 1.0).backward(torch.tensor(seed_vals, dtype=torch.float64))
    _assert_grad_close(x.grad, xt.grad, "x.grad with explicit seed")
    check.that(y.grad is None, "non-leaf y.grad must remain None")

    # Single-element 2-D tensor (1, 1) allows implicit seed.
    s = nb.tensor([[2.5]], dtype=dd.float64, requires_grad=True)
    out_s = s * 4.0 + 0.5
    out_s.backward()
    st = torch.tensor([[2.5]], dtype=torch.float64, requires_grad=True)
    (st * 4.0 + 0.5).backward()
    _assert_grad_close(s.grad, st.grad, "single-element (1, 1) tensor grad")


@case("leaf .grad accumulates across separate forward passes", public=True)
def leaf_accumulation_across_passes(ctx):
    nb = ctx.solution
    x = nb.tensor([1.0, -2.0, 3.5], dtype=dd.float64, requires_grad=True)
    seed = nb.tensor([0.5, 2.0, -1.5], dtype=dd.float64)

    # Two distinct graphs (never calling backward twice on the same graph).
    y1 = x * 2.0
    y1.backward(seed)
    y2 = x * 5.0
    y2.backward(seed)

    xt = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float64, requires_grad=True)
    seed_t = torch.tensor([0.5, 2.0, -1.5], dtype=torch.float64)
    (xt * 2.0).backward(seed_t)
    (xt * 5.0).backward(seed_t)
    _assert_grad_close(x.grad, xt.grad, "accumulated x.grad across two graphs")

    # Verify caller's seed tensor was not mutated by in-place accumulation.
    check.allclose(
        np.asarray(seed.tolist(), dtype=np.float64),
        np.asarray([0.5, 2.0, -1.5], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        label="caller seed tensor must not be mutated",
    )

    # Also verify seed is not mutated when forwarded directly to AccumulateGrad
    # (via leaf.backward(seed) twice and via AddBackward, which passes seed unchanged).
    x2 = nb.tensor([1.0, -2.0, 3.5], dtype=dd.float64, requires_grad=True)
    seed2 = nb.tensor([0.5, 2.0, -1.5], dtype=dd.float64)
    x2.backward(seed2)
    x2.backward(seed2)
    check.allclose(
        np.asarray(x2.grad.tolist(), dtype=np.float64),
        np.asarray([1.0, 4.0, -3.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="direct leaf.backward(seed) twice accumulates to 2 * seed",
    )
    check.allclose(
        np.asarray(seed2.tolist(), dtype=np.float64),
        np.asarray([0.5, 2.0, -1.5], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        label="caller seed tensor must not be mutated by direct leaf.backward(seed)",
    )

    x3 = nb.tensor([1.0, -2.0, 3.5], dtype=dd.float64, requires_grad=True)
    b3 = nb.tensor([0.25, -0.5, 1.0], dtype=dd.float64, requires_grad=False)
    seed3 = nb.tensor([0.5, 2.0, -1.5], dtype=dd.float64)
    (x3 + b3).backward(seed3)
    (x3 + b3).backward(seed3)
    check.allclose(
        np.asarray(seed3.tolist(), dtype=np.float64),
        np.asarray([0.5, 2.0, -1.5], dtype=np.float64),
        rtol=0.0,
        atol=0.0,
        label="caller seed tensor must not be mutated through AddBackward",
    )


@case("non-grad tensor raises RuntimeError and direct leaf.backward() seeds 1.0", public=True)
def non_grad_error_and_leaf_backward(ctx):
    nb = ctx.solution
    no_grad = nb.tensor(3.0, dtype=dd.float64, requires_grad=False)
    check.raises(RuntimeError, lambda: no_grad.backward(), label="backward() on requires_grad=False")

    leaf = nb.tensor(4.0, dtype=dd.float64, requires_grad=True)
    leaf.backward()
    lt = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    lt.backward()
    _assert_grad_close(leaf.grad, lt.grad, "direct leaf.backward() grad")


@case("deeper tree with distinct shapes and mixed grad/non-grad leaves")
def deeper_tree_mixed_leaves(ctx):
    nb = ctx.solution
    # Shape (2, 1, 3): distinct axis sizes with a size-1 axis.
    a_v = [[[1.2, -0.5, 2.3]], [[0.4, 1.8, -1.1]]]
    b_v = [[[-0.7, 2.1, 0.3]], [[1.5, -0.9, 0.6]]]
    c_v = [[[0.8, 1.4, -2.0]], [[-1.3, 0.5, 1.7]]]
    d_v = [[[2.0, -1.0, 0.5]], [[0.25, 3.0, -0.4]]]
    seed_v = [[[0.3, -0.8, 1.2]], [[-0.5, 0.9, 0.4]]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    c = nb.tensor(c_v, dtype=dd.float64, requires_grad=False)
    d = nb.tensor(d_v, dtype=dd.float64, requires_grad=True)

    left = a * b
    right = c + d
    out = left * right + nb.tensor(seed_v, dtype=dd.float64, requires_grad=False)
    out.backward(nb.tensor(seed_v, dtype=dd.float64))

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    ct = torch.tensor(c_v, dtype=torch.float64, requires_grad=False)
    dt = torch.tensor(d_v, dtype=torch.float64, requires_grad=True)
    out_t = (at * bt) * (ct + dt) + torch.tensor(seed_v, dtype=torch.float64)
    out_t.backward(torch.tensor(seed_v, dtype=torch.float64))

    _assert_grad_close(a.grad, at.grad, "a.grad")
    _assert_grad_close(b.grad, bt.grad, "b.grad")
    _assert_grad_close(d.grad, dt.grad, "d.grad")
    check.that(c.grad is None, "non-grad leaf c.grad must stay None")
    check.that(left.grad is None and right.grad is None and out.grad is None, "non-leaf grads must stay None")


@case("float32 tree and AccumulateGrad.apply with None")
def float32_tree_and_none_grad(ctx):
    nb = ctx.solution
    x_v = [[0.5, -1.25, 2.0], [1.5, 0.75, -0.5]]
    w_v = [[-2.0, 0.5, 1.25], [0.25, -1.5, 3.0]]
    b_v = [[1.0, 2.0, -1.0], [0.5, -0.5, 1.5]]
    seed_v = [[1.0, -0.5, 0.25], [-2.0, 1.5, 0.5]]

    x = nb.tensor(x_v, dtype=dd.float32, requires_grad=True)
    w = nb.tensor(w_v, dtype=dd.float32, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float32, requires_grad=True)
    y = (x + b) * w
    y.backward(nb.tensor(seed_v, dtype=dd.float32))

    xt = torch.tensor(x_v, dtype=torch.float32, requires_grad=True)
    wt = torch.tensor(w_v, dtype=torch.float32, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float32, requires_grad=True)
    ((xt + bt) * wt).backward(torch.tensor(seed_v, dtype=torch.float32))

    _assert_grad_close(x.grad, xt.grad, "float32 x.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(w.grad, wt.grad, "float32 w.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(b.grad, bt.grad, "float32 b.grad", rtol=1e-5, atol=1e-6)

    # AccumulateGrad.apply(None) must be a no-op returning ().
    leaf = nb.tensor(1.0, dtype=dd.float64, requires_grad=True)
    acc = nb.AccumulateGrad(leaf)
    res = acc.apply(None)
    check.equal(res, (), label="AccumulateGrad.apply(None)")
    check.that(leaf.grad is None, "AccumulateGrad.apply(None) must leave leaf.grad as None")


@case("backward restores _grad_enabled even if a custom node raises")
def restores_grad_enabled_on_error(ctx):
    nb = ctx.solution

    class FailingNode(nb.Node):
        def apply(self, grad):
            raise ValueError("boom")

    x = nb.Tensor(dd.tensor(1.0, dtype=dd.float64), requires_grad=True, grad_fn=FailingNode())
    check.raises(ValueError, lambda: x.backward(), label="custom failing node")
    check.that(
        nb._grad_enabled is True,
        "_grad_enabled must be restored in a finally block even when apply raises",
    )


@case("MulBackward.apply and AccumulateGrad.apply respect _grad_enabled and edge guards")
def mul_and_accum_grad_enabled_and_edge_guard(ctx):
    nb = ctx.solution
    a = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([4.0, 5.0], dtype=dd.float64, requires_grad=False)
    p = a * b
    seed = nb.tensor([1.5, -2.0], dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        ga, gb = p.grad_fn.apply(seed)
        check.that(
            isinstance(ga, nb.Tensor) and ga.requires_grad is True and ga.grad_fn is not None,
            "MulBackward.apply must use differentiable nabla arithmetic when _grad_enabled=True",
        )
        check.allclose(
            np.asarray(ga.tolist(), dtype=np.float64),
            np.asarray([6.0, -10.0], dtype=np.float64),
            rtol=1e-9,
            atol=1e-9,
            label="MulBackward.apply grad for a",
        )
        check.that(
            gb is None,
            "MulBackward.apply must return None for an operand whose edge has function is None",
        )

        leaf = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        acc = nb.AccumulateGrad(leaf)
        g1 = nb.tensor([0.5, -1.0], dtype=dd.float64, requires_grad=True)
        g2 = nb.tensor([1.5, 2.0], dtype=dd.float64, requires_grad=True)
        try:
            acc.apply(g1)
        except NotImplementedError as exc:
            check.that(
                not exc.args,
                "AccumulateGrad.apply with _grad_enabled=True hand-off should raise bare NotImplementedError",
            )
        else:
            check.that(
                leaf.grad is not None and leaf.grad.requires_grad is True,
                "AccumulateGrad.apply with _grad_enabled=True must preserve requires_grad on leaf.grad",
            )
            acc.apply(g2)
            check.that(
                leaf.grad.requires_grad is True and leaf.grad.grad_fn is not None,
                "AccumulateGrad.apply with _grad_enabled=True must accumulate differentiably (grad_fn is not None)",
            )
            check.allclose(
                np.asarray(leaf.grad.tolist(), dtype=np.float64),
                np.asarray([2.0, 1.0], dtype=np.float64),
                rtol=1e-9,
                atol=1e-9,
                label="AccumulateGrad.apply differentiable sum",
            )
    finally:
        nb._grad_enabled = prev


@case("Engine._run_chain is iterative and handles a 1,500-node chain without RecursionError")
def deep_chain_no_recursion(ctx):
    nb = ctx.solution
    x = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    y = x
    for _ in range(1500):
        y = y + 1.0
    y.backward()
    check.allclose(
        np.asarray(x.grad.tolist(), dtype=np.float64),
        np.asarray(1.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="1,500-node chain x.grad",
    )
