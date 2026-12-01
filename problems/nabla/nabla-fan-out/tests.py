"""Tests for nabla-fan-out, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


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


def _check_topo_invariant(order, roots, label):
    """Verify reachability, uniqueness, and consumer-before-input ordering of topo_sort."""
    # Compute exact reachable set iteratively.
    expected = set()
    stack = [r for r in roots if r is not None]
    while stack:
        n = stack.pop()
        if n in expected:
            continue
        expected.add(n)
        for e in n.next_edges:
            if e.function is not None and e.function not in expected:
                stack.append(e.function)

    check.equal(
        len(order),
        len(set(order)),
        label=f"{label}: topo_sort must not contain duplicate nodes",
    )
    check.equal(
        len(order),
        len(expected),
        label=f"{label}: topo_sort reachable node count",
    )
    check.that(
        set(order) == expected,
        f"{label}: topo_sort returned a different node set than the reachable graph",
    )

    pos = {node: idx for idx, node in enumerate(order)}
    for u in order:
        for e in u.next_edges:
            if e.function is not None:
                check.that(
                    pos[u] < pos[e.function],
                    f"{label}: topological order violated; {type(u).__name__} (pos {pos[u]}) "
                    f"must appear before its input {type(e.function).__name__} (pos {pos[e.function]})",
                )


@case("worked example: x * x and diamond DAG with single-execution check", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. Self-multiplication: y = x * x at x = 3.0 -> grad = 6.0.
    x = nb.tensor(3.0, dtype=dd.float64, requires_grad=True)
    y = x * x
    y.backward()

    xt = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    (xt * xt).backward()
    _assert_grad_close(x.grad, xt.grad, "x.grad for x * x")

    # 2. Diamond: a = 2.0, u = a * 2, v = a * 3, out = u * v + u = 6a^2 + 2a -> grad = 26.0.
    a = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    u = a * 2.0
    v = a * 3.0
    out = u * v + u

    # Spy on u.grad_fn.apply to verify it runs exactly once with summed gradient 7.0.
    u_node = u.grad_fn
    orig_apply = u_node.apply
    seen_grads = []

    def spy_apply(g):
        seen_grads.append(g.item())
        return orig_apply(g)

    u_node.apply = spy_apply
    out.backward()

    at = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    ut = at * 2.0
    vt = at * 3.0
    (ut * vt + ut).backward()
    _assert_grad_close(a.grad, at.grad, "a.grad on diamond out = u * v + u")
    check.equal(
        len(seen_grads),
        1,
        label="shared node MulBackward(u) apply call count (must run once after merging fan-out)",
    )
    check.allclose(
        np.asarray(seen_grads, dtype=np.float64),
        np.asarray([7.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="summed gradient arriving at MulBackward(u)",
    )


@case("topo_sort satisfies reachability, uniqueness, and edge ordering", public=True)
def topo_sort_invariant(ctx):
    nb = ctx.solution
    a = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(-2.0, dtype=dd.float64, requires_grad=True)
    u = a * b
    v = u + a
    w = u * v + b

    order = nb.topo_sort([None, w.grad_fn, w.grad_fn, v.grad_fn])
    _check_topo_invariant(order, [w.grad_fn, v.grad_fn], "diamond with duplicate/None roots")

    check.equal(nb.topo_sort([]), [], label="topo_sort([])")
    check.equal(nb.topo_sort([None]), [], label="topo_sort([None])")


@case("multi-root backward and duplicate roots sum incoming seeds", public=True)
def multi_root_and_duplicate_roots(ctx):
    nb = ctx.solution

    # Two distinct roots sharing leaves on shape (2, 3).
    a_v = [[1.0, -2.0, 0.5], [3.0, 1.5, -1.0]]
    b_v = [[0.5, 1.0, -1.5], [2.0, -0.5, 0.25]]
    g1_v = [[1.0, 0.5, -1.0], [2.0, 1.0, 0.5]]
    g2_v = [[-0.5, 2.0, 1.5], [0.25, -1.0, 3.0]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    y1 = a * b + a
    y2 = a * a + b
    nb.Engine.backward(
        [y1, y2],
        [nb.tensor(g1_v, dtype=dd.float64), nb.tensor(g2_v, dtype=dd.float64)],
    )

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    torch.autograd.backward(
        [at * bt + at, at * at + bt],
        [torch.tensor(g1_v, dtype=torch.float64), torch.tensor(g2_v, dtype=torch.float64)],
    )
    _assert_grad_close(a.grad, at.grad, "multi-root a.grad")
    _assert_grad_close(b.grad, bt.grad, "multi-root b.grad")

    # Same root passed twice in roots must sum both seed gradients.
    x = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
    z = x * 2.5
    nb.Engine.backward(
        [z, z],
        [
            nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64),
            nb.tensor([0.5, -1.0, 4.0], dtype=dd.float64),
        ],
    )
    xt = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float64, requires_grad=True)
    zt = xt * 2.5
    torch.autograd.backward(
        [zt, zt],
        [
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
            torch.tensor([0.5, -1.0, 4.0], dtype=torch.float64),
        ],
    )
    _assert_grad_close(x.grad, xt.grad, "duplicate-root x.grad")


@case("multi-output node routes gradients to distinct input_nr slots", public=True)
def multi_output_input_nr(ctx):
    nb = ctx.solution
    received = []

    class PairSplitNode(nb.Node):
        def __init__(self, inp):
            super().__init__(
                next_edges=(nb._make_edge(inp),),
                input_metadata=(nb.InputMetadata(inp.shape, inp.dtype, inp.device),),
                num_inputs=2,
            )

        def apply(self, g0, g1):
            received.append(
                (g0.item() if g0 is not None else None, g1.item() if g1 is not None else None)
            )
            acc = None
            if g0 is not None:
                acc = g0 * 2.0
            if g1 is not None:
                term = g1 * 5.0
                acc = term if acc is None else acc + term
            return (acc,)

    x = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    node = PairSplitNode(x)
    out0 = nb.Tensor(x.data * 2.0, requires_grad=True, grad_fn=node, output_nr=0)
    out1 = nb.Tensor(x.data * 5.0, requires_grad=True, grad_fn=node, output_nr=1)
    y = out0 * 3.0 + out1 * 4.0
    y.backward()

    check.equal(
        len(received),
        1,
        label="2-output node apply call count",
    )
    check.that(
        received[0][0] is not None and received[0][1] is not None,
        f"both input_nr slots (0 and 1) must receive gradients, got {received[0]!r}",
    )
    check.allclose(
        np.asarray(received[0], dtype=np.float64),
        np.asarray([3.0, 4.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="gradients delivered to (slot 0, slot 1)",
    )
    check.allclose(
        np.asarray(x.grad.tolist(), dtype=np.float64),
        np.asarray(26.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="x.grad through 2-output node (3*2 + 4*5 = 26)",
    )

    # Only slot 1 populated (slot 0 is None) must still execute node.apply.
    received.clear()
    x2 = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    node2 = PairSplitNode(x2)
    out1_only = nb.Tensor(x2.data * 5.0, requires_grad=True, grad_fn=node2, output_nr=1)
    y2 = out1_only * 4.0
    y2.backward()
    check.equal(
        len(received),
        1,
        label="2-output node apply call count when only slot 1 receives a gradient",
    )
    check.that(
        received[0][0] is None and received[0][1] is not None,
        f"expected (None, 4.0) for slot-1-only backward, got {received[0]!r}",
    )
    check.allclose(
        np.asarray([received[0][1]], dtype=np.float64),
        np.asarray([4.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="slot 1 gradient when slot 0 is None",
    )
    check.allclose(
        np.asarray(x2.grad.tolist(), dtype=np.float64),
        np.asarray(20.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="x2.grad when only slot 1 is differentiated (4*5 = 20)",
    )

    # All-None seed gradient must skip node.apply completely.
    received.clear()
    x3 = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    node3 = PairSplitNode(x3)
    out0_skip = nb.Tensor(x3.data * 2.0, requires_grad=True, grad_fn=node3, output_nr=0)
    nb.Engine.backward([out0_skip], [None])
    check.equal(
        len(received),
        0,
        label="node.apply must not be called when all gradient slots are None",
    )
    check.that(x3.grad is None, "x3.grad must remain None when seed gradient is None")

    # Direct backward on a root with output_nr=1 must seed slot 1, not slot 0.
    received.clear()
    x4 = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    node4 = PairSplitNode(x4)
    out1_root = nb.Tensor(x4.data * 5.0, requires_grad=True, grad_fn=node4, output_nr=1)
    out1_root.backward()
    check.equal(
        len(received),
        1,
        label="2-output node apply call count on direct out1.backward()",
    )
    check.that(
        received[0][0] is None and received[0][1] is not None,
        f"direct out1.backward() must seed slot 1 (None, 1.0), got {received[0]!r}",
    )
    check.allclose(
        np.asarray([received[0][1]], dtype=np.float64),
        np.asarray([1.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="slot 1 seed for direct out1.backward()",
    )
    check.allclose(
        np.asarray(x4.grad.tolist(), dtype=np.float64),
        np.asarray(5.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="x4.grad for direct out1.backward()",
    )


@case("deep chained diamonds stay linear in node evaluations")
def deep_chained_diamonds(ctx):
    nb = ctx.solution
    # Distinct non-square shape (2, 1, 3), 12 chained diamonds (2^12 = 4096 paths).
    raw = [[[0.3, -0.2, 0.4]], [[-0.1, 0.25, -0.35]]]
    seed_v = [[[0.5, -1.0, 0.75]], [[1.25, -0.25, 0.5]]]

    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)

    first_node = None
    h = x
    ht = xt
    for k in range(12):
        # Small scale 0.3 keeps values well-conditioned across 12 layers.
        left = h * 0.3 + 0.1
        if first_node is None:
            first_node = left.grad_fn
        right = h * 0.25 + float(k + 1) * 0.05
        h = left * right + h * 0.5

        left_t = ht * 0.3 + 0.1
        right_t = ht * 0.25 + float(k + 1) * 0.05
        ht = left_t * right_t + ht * 0.5

    calls = 0
    orig_apply = first_node.apply

    def counted_apply(g):
        nonlocal calls
        calls += 1
        return orig_apply(g)

    first_node.apply = counted_apply
    h.backward(nb.tensor(seed_v, dtype=dd.float64))
    ht.backward(torch.tensor(seed_v, dtype=torch.float64))

    check.equal(
        calls,
        1,
        label="first-layer node apply call count across 12 chained diamonds (must be 1, not exponential)",
    )
    _assert_grad_close(x.grad, xt.grad, "12-layer chained diamond x.grad")


@case("topo_sort is iterative and handles a 1,500-node chain without RecursionError")
def deep_chain_no_recursion(ctx):
    nb = ctx.solution
    depth = 1500
    prev = nb.Node()
    for _ in range(depth - 1):
        prev = nb.Node(next_edges=(nb.Edge(prev, 0),))

    order = nb.topo_sort([prev])
    check.equal(len(order), depth, label="1,500-node chain topo_sort length")
    check.that(order[0] is prev, "root node must appear first in reverse topological order")
    _check_topo_invariant(order, [prev], "1,500-node chain")


@case("seeded random fan-out DAGs match PyTorch 2.15")
def random_dags_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    shape = (2, 3)

    for trial in range(6):
        a_v = [[rng.uniform(-1.0, 1.0) for _ in range(shape[1])] for _ in range(shape[0])]
        b_v = [[rng.uniform(-1.0, 1.0) for _ in range(shape[1])] for _ in range(shape[0])]
        c_v = [[rng.uniform(-1.0, 1.0) for _ in range(shape[1])] for _ in range(shape[0])]
        seed_v = [[rng.uniform(-1.0, 1.0) for _ in range(shape[1])] for _ in range(shape[0])]

        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        c = nb.tensor(c_v, dtype=dd.float64, requires_grad=True)
        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
        ct = torch.tensor(c_v, dtype=torch.float64, requires_grad=True)

        nodes_n = [a, b, c]
        nodes_t = [at, bt, ct]
        for _ in range(8):
            i = rng.randrange(len(nodes_n))
            j = rng.randrange(len(nodes_n))
            if rng.random() < 0.5:
                nodes_n.append(nodes_n[i] + nodes_n[j])
                nodes_t.append(nodes_t[i] + nodes_t[j])
            else:
                nodes_n.append(nodes_n[i] * nodes_n[j])
                nodes_t.append(nodes_t[i] * nodes_t[j])

        out_n = nodes_n[-1]
        out_t = nodes_t[-1]
        order = nb.topo_sort([out_n.grad_fn])
        _check_topo_invariant(order, [out_n.grad_fn], f"random DAG trial {trial}")

        out_n.backward(nb.tensor(seed_v, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_v, dtype=torch.float64))

        for name, ln, lt in [("a", a, at), ("b", b, bt), ("c", c, ct)]:
            if lt.grad is None:
                check.that(ln.grad is None, f"trial {trial} {name}.grad expected None")
            else:
                _assert_grad_close(ln.grad, lt.grad, f"trial {trial} {name}.grad")


@case("broadcast shape mismatch raises NotImplementedError until un-broadcasting is added")
def broadcast_shape_handoff(ctx):
    nb = ctx.solution
    a_v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    b_v = [[0.5, -1.0, 2.0]]
    seed_v = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    y = a + b
    prev_grad = nb._grad_enabled
    try:
        try:
            y.backward(nb.tensor(seed_v, dtype=dd.float64))
        except NotImplementedError:
            check.that(
                nb._grad_enabled is True,
                "_grad_enabled must be restored in a finally block even when backward raises",
            )
            return
    finally:
        nb._grad_enabled = prev_grad

    check.that(
        nb._grad_enabled is True,
        "_grad_enabled must be restored to True after backward",
    )

    # From nabla-broadcast-arith onward, un-broadcasting runs and must match PyTorch.
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    (at + bt).backward(torch.tensor(seed_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "broadcast a.grad")
    _assert_grad_close(b.grad, bt.grad, "broadcast b.grad (must have shape (1, 3))")
