"""Tests for nabla-graph-lifetime, a lesson of the chain `nabla`."""

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a leaf's nabla.Tensor .grad against a torch.Tensor .grad."""
    check.that(got_grad is not None, f"{label}: expected a Tensor gradient, got None")
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _check_freed_error(fn, label):
    """Assert that calling fn raises RuntimeError mentioning a second backward / freed tensors."""
    try:
        fn()
    except RuntimeError as exc:
        msg = str(exc).lower()
        check.that(
            "second time" in msg or "freed" in msg or "retain_graph" in msg,
            f"{label}: expected RuntimeError mentioning freed graph / retain_graph, got: {exc}",
        )
        return
    except (ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
        check.that(
            False,
            f"{label}: expected RuntimeError on freed saved tensors, got {type(exc).__name__}: {exc}",
        )
    check.that(
        False,
        f"{label}: expected RuntimeError when accessing freed saved tensors, but call succeeded",
    )


@case("worked example: MulBackward frees after backward; retain_graph keeps and accumulates", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. Default retain_graph=False frees saved tensors so a 2nd backward raises RuntimeError.
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = (x * x).sum()
    y.backward()

    xt = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    (xt * xt).sum().backward()
    _assert_grad_close(x.grad, xt.grad, "first backward x.grad")
    _check_freed_error(y.backward, "second backward on (x * x).sum() without retain_graph")

    # 2. retain_graph=True keeps saved tensors for 2nd pass (2x grad), then retain_graph=False frees.
    x2 = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y2 = (x2 * x2).sum()
    mul_node = y2.grad_fn.next_edges[0].function

    y2.backward(retain_graph=True)
    check.that(
        mul_node._freed is False and len(mul_node._saved) > 0,
        "retain_graph=True must keep MulBackward._freed False and _saved populated",
    )
    xt2 = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    yt2 = (xt2 * xt2).sum()
    yt2.backward(retain_graph=True)
    _assert_grad_close(x2.grad, xt2.grad, "1st backward(retain_graph=True)")

    y2.backward(retain_graph=False)
    yt2.backward(retain_graph=False)
    _assert_grad_close(x2.grad, xt2.grad, "2nd backward(retain_graph=False) accumulates 2x grad")
    check.that(
        mul_node._freed is True and mul_node._saved == (),
        "retain_graph=False must mark MulBackward._freed True and clear _saved to ()",
    )
    _check_freed_error(y2.backward, "3rd backward after retain_graph=False")


@case("stateless ops (add, sub, neg) succeed on a second backward like PyTorch 2.15", public=True)
def stateless_ops_second_backward(ctx):
    nb = ctx.solution
    for name, fn_nb, fn_th in [
        ("add", lambda x: (x + 5.0).sum(), lambda x: (x + 5.0).sum()),
        ("sub", lambda x: (x - 2.0).sum(), lambda x: (x - 2.0).sum()),
        ("neg", lambda x: (-x).sum(), lambda x: (-x).sum()),
    ]:
        x = nb.tensor([1.0, -2.0, 3.5], dtype=dd.float64, requires_grad=True)
        y = fn_nb(x)
        y.backward()
        y.backward()

        xt = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float64, requires_grad=True)
        yt = fn_th(xt)
        yt.backward()
        yt.backward()
        _assert_grad_close(x.grad, xt.grad, f"stateless {name} 2x backward")


@case("direct release_variables clears _saved, sets _freed, and makes saved_tensors raise", public=True)
def direct_release_variables(ctx):
    nb = ctx.solution
    x = nb.tensor([1.5, -2.5], dtype=dd.float64, requires_grad=True)
    y = x.exp()
    node = y.grad_fn

    check.that(len(node.saved_tensors) == 1, "ExpBackward must have 1 saved tensor before release")
    node.release_variables()
    check.equal(
        node._saved,
        (),
        label="node._saved after release_variables() must be empty tuple () to drop references",
    )
    check.that(node._freed is True, "node._freed must be True after release_variables()")
    _check_freed_error(lambda: node.saved_tensors, "direct access to node.saved_tensors after release")


@case("stateful ops (div, exp, matmul, custom Function) free after backward and honor retain_graph")
def stateful_ops_lifecycle(ctx):
    nb = ctx.solution

    class SquareFn(nb.Function):
        @staticmethod
        def forward(fctx, t):
            fctx.save_for_backward(t)
            return nb.Tensor(t.data * t.data)

        @staticmethod
        def backward(fctx, g):
            (t,) = fctx.saved_tensors
            return g * t * 2.0

    cases = [
        (
            "div",
            [[2.0, 4.0, 6.0], [1.0, 3.0, 5.0]],
            lambda x: (x / 2.0 + 3.0 / x).sum(),
            lambda x: (x / 2.0 + 3.0 / x).sum(),
        ),
        (
            "exp",
            [0.2, -0.5, 1.1],
            lambda x: x.exp().sum(),
            lambda x: x.exp().sum(),
        ),
        (
            "matmul",
            [[1.0, 2.0, -1.0], [0.5, -1.5, 2.0]],
            lambda x: (x @ nb.tensor([[1.0, 2.0], [3.0, -1.0], [0.5, 1.5]], dtype=dd.float64)).sum(),
            lambda x: (x @ torch.tensor([[1.0, 2.0], [3.0, -1.0], [0.5, 1.5]], dtype=torch.float64)).sum(),
        ),
        (
            "custom_function",
            [1.5, -2.0, 3.0],
            lambda x: SquareFn.apply(x).sum(),
            lambda x: (x * x).sum(),
        ),
    ]

    for name, vals, fn_nb, fn_th in cases:
        # Without retain_graph: 2nd call raises.
        x = nb.tensor(vals, dtype=dd.float64, requires_grad=True)
        y = fn_nb(x)
        y.backward()
        _check_freed_error(y.backward, f"{name}: 2nd backward without retain_graph")

        # With retain_graph=True: 2nd call succeeds and matches PyTorch 2x grad.
        x2 = nb.tensor(vals, dtype=dd.float64, requires_grad=True)
        y2 = fn_nb(x2)
        y2.backward(retain_graph=True)
        y2.backward(retain_graph=False)

        xt = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        yt = fn_th(xt)
        yt.backward(retain_graph=True)
        yt.backward(retain_graph=False)
        _assert_grad_close(x2.grad, xt.grad, f"{name}: 2x backward with retain_graph")
        _check_freed_error(y2.backward, f"{name}: 3rd backward after retain_graph=False")


@case("shared subgraph with two losses requires retain_graph=True on the first loss")
def shared_subgraph_two_losses(ctx):
    nb = ctx.solution
    x_v = [[1.0, -2.0, 0.5], [2.5, 1.5, -1.0]]
    w_v = [[0.5, 1.0, -0.5], [1.5, -2.0, 0.25]]

    # 1. retain_graph=True on loss1 keeps shared h = x * w alive for loss2.
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    h = x * w
    l1 = (h * 2.0).sum()
    l2 = (h * 3.0).sum()
    l1.backward(retain_graph=True)
    l2.backward()

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)
    ht = xt * wt
    (ht * 2.0).sum().backward(retain_graph=True)
    (ht * 3.0).sum().backward()
    _assert_grad_close(x.grad, xt.grad, "shared subgraph x.grad")
    _assert_grad_close(w.grad, wt.grad, "shared subgraph w.grad")
    _check_freed_error(l2.backward, "l2.backward a second time after default retain_graph=False")

    # 2. Without retain_graph=True on loss1, loss2 raises RuntimeError on freed shared node.
    x2 = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    w2 = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    h2 = x2 * w2
    l1_b = (h2 * 2.0).sum()
    l2_b = (h2 * 3.0).sum()
    l1_b.backward()
    _check_freed_error(l2_b.backward, "l2.backward after l1 freed shared subgraph")


@case("eager per-node release frees downstream saved tensors before upstream nodes run")
def eager_per_node_release(ctx):
    nb = ctx.solution
    x = nb.tensor([0.5, -1.0, 1.5], dtype=dd.float64, requires_grad=True)
    m = x * 2.0
    e = m.exp()
    loss = e.sum()

    exp_node = e.grad_fn
    mul_node = m.grad_fn
    observed_exp_state = []
    orig_mul_apply = mul_node.apply

    def _spy_mul(g):
        observed_exp_state.append((exp_node._freed, exp_node._saved))
        return orig_mul_apply(g)

    mul_node.apply = _spy_mul
    loss.backward()

    check.equal(len(observed_exp_state), 1, label="MulBackward spy count")
    freed, saved = observed_exp_state[0]
    check.that(
        freed is True and saved == (),
        "eager release violated: ExpBackward must be released (_freed=True, _saved=()) "
        f"immediately after ExpBackward.apply, before MulBackward.apply runs; got freed={freed}, saved={saved!r}",
    )


@case("fresh forward pass on the same leaf accumulates cleanly after earlier graph is freed")
def fresh_forward_accumulates_after_free(ctx):
    nb = ctx.solution
    x = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
    y1 = (x * x).sum()
    y1.backward()
    check.that(
        x._grad_accumulator._freed is False,
        "AccumulateGrad sink must never be freed by backward()",
    )
    _check_freed_error(y1.backward, "reusing freed y1 graph")

    # Build a new graph on the same leaf x: AccumulateGrad must still accumulate cleanly.
    y2 = (x * 5.0).sum()
    y2.backward()

    xt = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float64, requires_grad=True)
    (xt * xt).sum().backward()
    (xt * 5.0).sum().backward()
    _assert_grad_close(x.grad, xt.grad, "leaf .grad across two separate graphs")
