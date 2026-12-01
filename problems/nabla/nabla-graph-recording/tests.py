"""Tests for nabla-graph-recording, a lesson of the chain `nabla`."""

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_tensor_close(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor's values and shape against a torch.Tensor."""
    check.equal(
        got.shape,
        tuple(expected_torch.shape),
        label=f"{label} shape",
    )
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("worked example: graph for y = (x * w) + b and leaf reuse", public=True)
def worked_example(ctx):
    nb = ctx.solution
    x = nb.tensor([2.0, -1.0], dtype=dd.float64, requires_grad=True)
    w = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([0.5, -0.5], dtype=dd.float64, requires_grad=False)

    xt = torch.tensor([2.0, -1.0], dtype=torch.float64, requires_grad=True)
    wt = torch.tensor([3.0, 4.0], dtype=torch.float64, requires_grad=True)
    bt = torch.tensor([0.5, -0.5], dtype=torch.float64, requires_grad=False)

    for name, t, req in [("x", x, True), ("w", w, True), ("b", b, False)]:
        check.that(
            t.is_leaf is True,
            f"leaf tensor {name}: expected is_leaf=True, got {t.is_leaf}",
        )
        check.that(
            t.grad_fn is None,
            f"leaf tensor {name}: expected grad_fn=None, got {t.grad_fn!r}",
        )
        check.that(
            t.requires_grad is req,
            f"leaf tensor {name}: expected requires_grad={req}, got {t.requires_grad}",
        )
        check.that(t.grad is None, f"leaf tensor {name}: expected initial grad=None")
        check.equal(t.output_nr, 0, label=f"{name}.output_nr")
        check.that(
            t._retains_grad is False,
            f"leaf tensor {name}: expected _retains_grad=False",
        )

    p = x * w
    pt = xt * wt
    _assert_tensor_close(p, pt, "p = x * w")
    check.that(p.requires_grad is True, "p = x * w must have requires_grad=True")
    check.that(p.is_leaf is False, "p = x * w is a recorded output, so is_leaf must be False")
    check.that(p._retains_grad is False, "p = x * w must initialize _retains_grad=False")
    check.that(
        isinstance(p.grad_fn, nb.MulBackward),
        f"p.grad_fn: expected MulBackward, got {type(p.grad_fn).__name__}",
    )
    check.equal(p.grad_fn.num_inputs, 1, label="p.grad_fn.num_inputs")
    check.equal(len(p.grad_fn.next_edges), 2, label="len(p.grad_fn.next_edges)")
    acc_x = p.grad_fn.next_edges[0].function
    acc_w = p.grad_fn.next_edges[1].function
    check.that(
        isinstance(acc_x, nb.AccumulateGrad) and acc_x.variable is x,
        "p.grad_fn.next_edges[0] must target AccumulateGrad(x)",
    )
    check.that(
        isinstance(acc_w, nb.AccumulateGrad) and acc_w.variable is w,
        "p.grad_fn.next_edges[1] must target AccumulateGrad(w)",
    )
    check.equal(p.grad_fn.next_edges[0].input_nr, 0, label="p.grad_fn.next_edges[0].input_nr")
    check.equal(p.grad_fn.next_edges[1].input_nr, 0, label="p.grad_fn.next_edges[1].input_nr")
    check.that(
        x.grad_fn is None and w.grad_fn is None,
        "recording an op must leave leaf grad_fn as None",
    )
    saved = p.grad_fn.saved_tensors
    check.that(
        isinstance(saved, tuple),
        f"p.grad_fn.saved_tensors must return a tuple, got {type(saved).__name__}",
    )
    check.equal(len(saved), 2, label="len(p.grad_fn.saved_tensors)")
    check.that(
        saved[0] is x and saved[1] is w,
        "MulBackward must save operands in order (a, b) == (x, w)",
    )

    y = p + b
    yt = pt + bt
    _assert_tensor_close(y, yt, "y = p + b")
    check.that(y.requires_grad is True, "y = p + b must have requires_grad=True")
    check.that(y.is_leaf is False, "y = p + b must have is_leaf=False")
    check.that(
        isinstance(y.grad_fn, nb.AddBackward),
        f"y.grad_fn: expected AddBackward, got {type(y.grad_fn).__name__}",
    )
    check.equal(y.grad_fn.num_inputs, 1, label="y.grad_fn.num_inputs")
    check.that(
        isinstance(y.grad_fn.saved_tensors, tuple) and y.grad_fn.saved_tensors == (),
        f"AddBackward must not save tensors (expected ()), got {y.grad_fn.saved_tensors!r}",
    )
    check.equal(len(y.grad_fn.next_edges), 2, label="len(y.grad_fn.next_edges)")
    check.that(
        y.grad_fn.next_edges[0] == nb.Edge(p.grad_fn, 0),
        f"y.grad_fn.next_edges[0]: expected Edge(p.grad_fn, 0), got {y.grad_fn.next_edges[0]!r}",
    )
    check.that(
        y.grad_fn.next_edges[1] == nb.Edge(None, 0),
        "non-grad operand b must record Edge(None, 0) in next_edges[1]",
    )
    check.that(
        y.grad_fn.sequence_nr > p.grad_fn.sequence_nr,
        "later node AddBackward must have a strictly larger sequence_nr than MulBackward",
    )

    z = y + x
    check.that(
        z.grad_fn.next_edges[1].function is acc_x,
        "reusing leaf x must reuse the same cached AccumulateGrad sink",
    )
    check.that(
        x._grad_accumulator is acc_x,
        "leaf x must cache its AccumulateGrad sink on _grad_accumulator",
    )


@case("non-grad operations and scalar operands", public=True)
def non_grad_and_scalars(ctx):
    nb = ctx.solution
    p = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=False)
    q = nb.tensor([1.5, 0.5, -2.0], dtype=dd.float64, requires_grad=False)

    s = p + q
    m = s * 5.0 + 1.0
    for name, t in [("p + q", s), ("(p + q) * 5.0 + 1.0", m)]:
        check.that(
            t.requires_grad is False,
            f"{name}: when no input requires grad, output requires_grad must be False",
        )
        check.that(
            t.grad_fn is None,
            f"{name}: when no input requires grad, output grad_fn must be None",
        )
        check.that(
            t.is_leaf is True,
            f"{name}: a tensor with requires_grad=False must have is_leaf=True",
        )

    x = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = 2.0 * x + 3.5
    yt = 2.0 * torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64) + 3.5
    _assert_tensor_close(y, yt, "2.0 * x + 3.5")
    check.that(y.requires_grad is True and y.is_leaf is False, "scalar ops on grad tensor must record")
    check.that(isinstance(y.grad_fn, nb.AddBackward), "outer op must be AddBackward")
    check.equal(len(y.grad_fn.next_edges), 2, label="len(AddBackward.next_edges)")
    check.that(y.grad_fn.next_edges[1] == nb.Edge(None, 0), "scalar rhs must get Edge(None, 0)")
    mul_node = y.grad_fn.next_edges[0].function
    check.that(isinstance(mul_node, nb.MulBackward), "inner op must be MulBackward")
    check.that(mul_node.next_edges[0] == nb.Edge(None, 0), "scalar lhs (via __rmul__) must get Edge(None, 0)")
    check.that(
        isinstance(mul_node.next_edges[1].function, nb.AccumulateGrad)
        and mul_node.next_edges[1].function.variable is x,
        "x on rhs of 2.0 * x must link to AccumulateGrad(x)",
    )


@case("validation errors on Tensor construction", public=True)
def validation_errors(ctx):
    nb = ctx.solution
    check.raises(TypeError, lambda: nb.Tensor([1.0, 2.0]), label="Tensor(list)")
    check.raises(TypeError, lambda: nb.Tensor(3.14), label="Tensor(float)")
    check.raises(
        RuntimeError,
        lambda: nb.tensor([1, 2, 3], dtype=dd.int64, requires_grad=True),
        label="int64 requires_grad=True",
    )
    check.raises(
        RuntimeError,
        lambda: nb.tensor([True, False], dtype=dd.bool, requires_grad=True),
        label="bool requires_grad=True",
    )

    dummy_node = nb.Node()
    raw_f = dd.tensor([1.0, 2.0], dtype=dd.float64)
    out = nb.Tensor(raw_f, requires_grad=False, grad_fn=dummy_node, output_nr=2)
    check.that(
        out.requires_grad is True,
        "passing a non-None grad_fn must force requires_grad=True",
    )
    check.that(out.is_leaf is False, "a tensor with grad_fn must have is_leaf=False")
    check.equal(out.output_nr, 2, label="out.output_nr")

    raw_i = dd.tensor([1, 2], dtype=dd.int64)
    check.raises(
        RuntimeError,
        lambda: nb.Tensor(raw_i, requires_grad=False, grad_fn=dummy_node),
        label="int64 Tensor with grad_fn",
    )


@case("Node base class, AccumulateGrad, and _make_edge", public=True)
def node_and_make_edge(ctx):
    nb = ctx.solution
    a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=False)

    n = nb.Node(next_edges=[nb.Edge(None, 0)], input_metadata=[], num_inputs=3)
    check.that(
        n.next_edges == (nb.Edge(None, 0),),
        f"Node.next_edges: expected (Edge(None, 0),), got {n.next_edges!r}",
    )
    check.that(
        n.input_metadata == (),
        f"Node.input_metadata: expected (), got {n.input_metadata!r}",
    )
    check.equal(n.num_inputs, 3, label="Node.num_inputs")
    check.that(isinstance(n.sequence_nr, int), "Node.sequence_nr must be an int")
    check.that(
        hasattr(n, "_saved") and hasattr(n, "_freed") and hasattr(n, "_hooks"),
        "Node must initialize _saved, _freed, _hooks",
    )
    check.that(n._freed is False, "Node._freed must start False")
    check.equal(n._hooks, {}, label="Node._hooks")
    empty_saved = n.saved_tensors
    check.that(
        isinstance(empty_saved, tuple) and empty_saved == (),
        f"fresh Node.saved_tensors must be () before save_for_backward, got {empty_saved!r}",
    )
    check.raises(NotImplementedError, lambda: n.apply(a), label="Node.apply")

    n.save_for_backward(a, None, b)
    saved = n.saved_tensors
    check.that(
        isinstance(saved, tuple),
        f"Node.saved_tensors must return a tuple, got {type(saved).__name__}",
    )
    check.equal(len(saved), 3, label="len(saved_tensors)")
    check.that(
        saved[0] is a and saved[1] is None and saved[2] is b,
        "saved_tensors must preserve tensors and None placeholders in order",
    )

    for arg, desc in [(None, "None"), (42, "42"), (b, "non-grad Tensor")]:
        e = nb._make_edge(arg)
        check.that(
            e == nb.Edge(None, 0),
            f"_make_edge({desc}): expected Edge(None, 0), got {e!r}",
        )

    e1 = nb._make_edge(a)
    e2 = nb._make_edge(a)
    check.that(
        isinstance(e1.function, nb.AccumulateGrad) and e1.function.variable is a,
        "_make_edge on grad leaf must target AccumulateGrad(leaf)",
    )
    check.that(
        e1.function.next_edges == (),
        f"AccumulateGrad.next_edges: expected (), got {e1.function.next_edges!r}",
    )
    check.that(
        e1.function.input_metadata == (),
        f"AccumulateGrad.input_metadata: expected (), got {e1.function.input_metadata!r}",
    )
    check.equal(e1.function.num_inputs, 1, label="AccumulateGrad.num_inputs")
    check.that(e1.function is e2.function, "_make_edge must reuse cached AccumulateGrad")

    non_leaf = nb.Tensor(dd.tensor([5.0], dtype=dd.float64), grad_fn=n, output_nr=2)
    e_non_leaf = nb._make_edge(non_leaf)
    check.that(
        e_non_leaf == nb.Edge(n, 2),
        f"_make_edge(non_leaf): expected Edge(grad_fn, 2), got {e_non_leaf!r}",
    )


@case("_grad_enabled = False suppresses graph recording")
def grad_disabled_suppresses_recording(ctx):
    nb = ctx.solution
    a = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]], dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        s = a + b
        m = a * b
    finally:
        nb._grad_enabled = prev

    for name, t in [("a + b under _grad_enabled=False", s), ("a * b under _grad_enabled=False", m)]:
        check.that(
            t.requires_grad is False,
            f"{name}: requires_grad must be False when _grad_enabled is False",
        )
        check.that(
            t.grad_fn is None,
            f"{name}: grad_fn must be None when _grad_enabled is False",
        )
        check.that(
            t.is_leaf is True,
            f"{name}: is_leaf must be True when recording is disabled",
        )

    # Confirm recording resumes once _grad_enabled is True again.
    s_on = a + b
    check.that(
        s_on.requires_grad is True and isinstance(s_on.grad_fn, nb.AddBackward),
        "recording must resume once _grad_enabled is restored to True",
    )


@case("mixed requires_grad operands preserve edge slots, metadata, and saved order")
def mixed_requires_grad_and_metadata(ctx):
    nb = ctx.solution
    # Distinct axis sizes (2, 1, 3) and (1, 4, 3) in float32.
    a_vals = [[[1.0, -2.0, 0.5]], [[3.0, 1.5, -1.0]]]
    b_vals = [[[0.25, 0.5, -0.5], [1.0, -1.0, 2.0], [0.0, 0.5, 1.5], [-0.5, 2.0, 0.25]]]

    a_grad = nb.tensor(a_vals, dtype=dd.float32, requires_grad=True)
    b_nograd = nb.tensor(b_vals, dtype=dd.float32, requires_grad=False)
    a_nograd = nb.tensor(a_vals, dtype=dd.float32, requires_grad=False)
    b_grad = nb.tensor(b_vals, dtype=dd.float32, requires_grad=True)

    at = torch.tensor(a_vals, dtype=torch.float32)
    bt = torch.tensor(b_vals, dtype=torch.float32)

    # Case 1: lhs requires grad, rhs does not.
    c1 = a_grad + b_nograd
    _assert_tensor_close(c1, at + bt, "a_grad + b_nograd", rtol=1e-5, atol=1e-6)
    check.that(
        c1.requires_grad is True and isinstance(c1.grad_fn, nb.AddBackward),
        "a_grad + b_nograd must record an AddBackward node when either operand requires grad",
    )
    check.equal(len(c1.grad_fn.next_edges), 2, label="len(c1.next_edges)")
    check.that(
        isinstance(c1.grad_fn.next_edges[0].function, nb.AccumulateGrad)
        and c1.grad_fn.next_edges[0].function.variable is a_grad,
        "lhs grad operand must occupy next_edges[0]",
    )
    check.that(
        c1.grad_fn.next_edges[1] == nb.Edge(None, 0),
        f"c1.next_edges[1]: expected Edge(None, 0), got {c1.grad_fn.next_edges[1]!r}",
    )
    expected_meta = (
        nb.InputMetadata((2, 1, 3), dd.float32, a_grad.device),
        nb.InputMetadata((1, 4, 3), dd.float32, b_nograd.device),
    )
    check.that(
        c1.grad_fn.input_metadata == expected_meta,
        f"c1.input_metadata: expected {expected_meta!r}, got {c1.grad_fn.input_metadata!r}",
    )

    # Case 2: lhs does not require grad, rhs requires grad.
    c2 = a_nograd + b_grad
    _assert_tensor_close(c2, at + bt, "a_nograd + b_grad", rtol=1e-5, atol=1e-6)
    check.that(
        c2.requires_grad is True and isinstance(c2.grad_fn, nb.AddBackward),
        "a_nograd + b_grad must record an AddBackward node when rhs requires grad",
    )
    check.equal(len(c2.grad_fn.next_edges), 2, label="len(c2.next_edges)")
    check.that(
        c2.grad_fn.next_edges[0] == nb.Edge(None, 0),
        f"c2.next_edges[0]: expected Edge(None, 0), got {c2.grad_fn.next_edges[0]!r}",
    )
    check.that(
        isinstance(c2.grad_fn.next_edges[1].function, nb.AccumulateGrad)
        and c2.grad_fn.next_edges[1].function.variable is b_grad,
        "rhs grad operand must occupy next_edges[1]",
    )

    # Case 3: MulBackward with rhs grad and distinct shapes checks saved_tensors order.
    m = a_nograd * b_grad
    _assert_tensor_close(m, at * bt, "a_nograd * b_grad", rtol=1e-5, atol=1e-6)
    check.that(
        m.requires_grad is True and isinstance(m.grad_fn, nb.MulBackward),
        "a_nograd * b_grad must record a MulBackward node when rhs requires grad",
    )
    check.that(
        m.grad_fn.next_edges[0] == nb.Edge(None, 0),
        f"m.next_edges[0]: expected Edge(None, 0), got {m.grad_fn.next_edges[0]!r}",
    )
    check.that(
        isinstance(m.grad_fn.next_edges[1].function, nb.AccumulateGrad)
        and m.grad_fn.next_edges[1].function.variable is b_grad,
        "rhs grad operand in mul must occupy next_edges[1]",
    )
    check.that(
        m.grad_fn.input_metadata == expected_meta,
        f"m.input_metadata: expected {expected_meta!r}, got {m.grad_fn.input_metadata!r}",
    )
    saved = m.grad_fn.saved_tensors
    check.equal(len(saved), 2, label="len(m.saved_tensors)")
    check.that(
        saved[0] is a_nograd and saved[1] is b_grad,
        "MulBackward must save (a_nograd, b_grad) in operand order",
    )


@case("shared leaf across multiple branches reuses one sink and keeps increasing sequence_nr")
def shared_leaf_and_sequence_order(ctx):
    nb = ctx.solution
    x = nb.tensor([[1.2, -0.4, 2.1], [0.7, 1.5, -1.3]], dtype=dd.float64, requires_grad=True)
    y = nb.tensor([[0.5, 1.1, -0.8], [-0.3, 0.9, 2.0]], dtype=dd.float64, requires_grad=True)

    xt = torch.tensor([[1.2, -0.4, 2.1], [0.7, 1.5, -1.3]], dtype=torch.float64)
    yt = torch.tensor([[0.5, 1.1, -0.8], [-0.3, 0.9, 2.0]], dtype=torch.float64)

    u = x * y
    v = x + y
    w = u * x
    out = w + v + x

    out_t = (xt * yt) * xt + (xt + yt) + xt
    _assert_tensor_close(out, out_t, "nested fan-out expression")

    sinks_for_x = [
        u.grad_fn.next_edges[0].function,
        v.grad_fn.next_edges[0].function,
        w.grad_fn.next_edges[1].function,
        out.grad_fn.next_edges[1].function,
    ]
    for idx, sink in enumerate(sinks_for_x):
        check.that(
            isinstance(sink, nb.AccumulateGrad) and sink.variable is x,
            f"occurrence {idx} of x must point to AccumulateGrad(x)",
        )
        check.that(
            sink is sinks_for_x[0],
            f"occurrence {idx} of x created a new AccumulateGrad instead of reusing the cached sink",
        )

    seq_nrs = [u.grad_fn.sequence_nr, v.grad_fn.sequence_nr, w.grad_fn.sequence_nr, out.grad_fn.sequence_nr]
    check.that(
        seq_nrs == sorted(seq_nrs) and len(set(seq_nrs)) == len(seq_nrs),
        f"sequence_nr must strictly increase with node creation order, got {seq_nrs}",
    )
