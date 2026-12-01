"""Tests for nabla-ready-queue, a lesson of the chain `nabla`."""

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


@case("worked example: asymmetric diamond deps, newest-first order, and grad 29.0", public=True)
def worked_example(ctx):
    nb = ctx.solution
    a = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    u = a * 2.0
    w = u + 1.0
    v = a * 3.0
    out = w * v + u

    mul_u = u.grad_fn
    add_w = w.grad_fn
    mul_v = v.grad_fn
    mul_wv = out.grad_fn.next_edges[0].function
    add_out = out.grad_fn
    acc_a = a._grad_accumulator

    deps = nb.compute_dependencies([add_out])
    check.equal(deps[add_out], 0, label="deps[Add(out)]")
    check.equal(deps[mul_wv], 1, label="deps[Mul(wv)]")
    check.equal(deps[mul_v], 1, label="deps[Mul(v)]")
    check.equal(deps[add_w], 1, label="deps[Add(w)]")
    check.equal(deps[mul_u], 2, label="deps[Mul(u)]")
    check.equal(deps[acc_a], 2, label="deps[AccumulateGrad(a)]")

    executed = []
    mul_u_grads = []

    for tag, node in [
        ("Add(out)", add_out),
        ("Mul(wv)", mul_wv),
        ("Mul(v)", mul_v),
        ("Add(w)", add_w),
        ("Mul(u)", mul_u),
        ("acc_a", acc_a),
    ]:
        orig = node.apply

        def _make_spy(name, fn):
            def _spy(*args):
                executed.append(name)
                if name == "Mul(u)":
                    mul_u_grads.append(args[0].item())
                return fn(*args)

            return _spy

        node.apply = _make_spy(tag, orig)

    out.backward()

    at = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    ut = at * 2.0
    wt = ut + 1.0
    vt = at * 3.0
    (wt * vt + ut).backward()

    _assert_grad_close(a.grad, at.grad, "a.grad on worked example")
    check.equal(
        len(mul_u_grads),
        1,
        label="Mul(u).apply call count (must wait for deps == 0 and run once)",
    )
    check.allclose(
        np.asarray(mul_u_grads, dtype=np.float64),
        np.asarray([7.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="summed gradient arriving at Mul(u)",
    )
    check.that(
        executed.index("Mul(v)") < executed.index("Add(w)"),
        "newest-first scheduling: Mul(v) (higher sequence_nr) must execute before Add(w) "
        f"when both are ready, got execution order {executed}",
    )


@case("InputBuffer slot summing and ReadyQueue max-heap ordering", public=True)
def input_buffer_and_ready_queue(ctx):
    nb = ctx.solution

    # InputBuffer: multi-slot accumulation, None ignored, fan-out summed.
    buf = nb.InputBuffer(3)
    check.that(
        hasattr(buf, "slots") and isinstance(buf.slots, list) and len(buf.slots) == 3,
        "InputBuffer must store a 3-element list on self.slots",
    )
    check.equal(buf.to_tuple(), (None, None, None), label="fresh InputBuffer slots")
    buf.add(0, None)
    check.equal(buf.to_tuple()[0], None, label="adding None leaves slot empty")
    buf.add(0, nb.tensor([1.0, -2.0], dtype=dd.float64))
    buf.add(0, nb.tensor([3.5, 4.0], dtype=dd.float64))
    buf.add(2, nb.tensor([5.0, 6.0], dtype=dd.float64))
    check.that(buf.slots[0] is not None and buf.slots[1] is None, "InputBuffer.slots updated in place")
    g0, g1, g2 = buf.to_tuple()
    check.allclose(
        np.asarray(g0.tolist(), dtype=np.float64),
        np.asarray([4.5, 2.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="InputBuffer slot 0 summed gradient",
    )
    check.that(g1 is None, f"InputBuffer unused slot 1 must stay None, got {g1!r}")
    check.allclose(
        np.asarray(g2.tolist(), dtype=np.float64),
        np.asarray([5.0, 6.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="InputBuffer slot 2 gradient",
    )

    # ReadyQueue: highest sequence_nr pops first, bool/len accurate, tie-safe.
    n1 = nb.Node()
    n2 = nb.Node()
    n3 = nb.Node()
    n4 = nb.Node()
    n4.sequence_nr = n2.sequence_nr  # force an exact sequence_nr tie

    rq = nb.ReadyQueue()
    check.that(not rq and len(rq) == 0, "empty ReadyQueue must be falsy with len 0")
    rq.push(n1)
    rq.push(n3)
    rq.push(n2)
    rq.push(n4)
    check.that(bool(rq) and len(rq) == 4, f"ReadyQueue expected len 4, got {len(rq)}")

    popped = [rq.pop() for _ in range(4)]
    check.that(not rq and len(rq) == 0, "drained ReadyQueue must be empty")
    check.that(
        popped[0] is n3 and popped[-1] is n1 and set(popped[1:3]) == {n2, n4},
        "ReadyQueue must pop highest sequence_nr first (newest first) and handle ties safely; "
        f"got sequence_nrs {[n.sequence_nr for n in popped]} vs expected descending",
    )


@case("compute_dependencies counts diamonds, duplicate edges, multi-root, and needed", public=True)
def compute_dependencies_cases(ctx):
    nb = ctx.solution

    # Self-multiplication x * x: two edges to the same AccumulateGrad sink.
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = (x * x).sum()
    deps_sq = nb.compute_dependencies([y.grad_fn])
    check.equal(deps_sq[y.grad_fn], 0, label="deps[SumBackward]")
    check.equal(deps_sq[y.grad_fn.next_edges[0].function], 1, label="deps[MulBackward]")
    check.equal(deps_sq[x._grad_accumulator], 2, label="deps[acc_x] for x * x")

    # Multi-level diamond with duplicate and None roots.
    a = nb.tensor(1.5, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(-2.0, dtype=dd.float64, requires_grad=True)
    u = a * b
    v = u + a
    w = u * v + v
    deps = nb.compute_dependencies([None, w.grad_fn, w.grad_fn])
    check.equal(deps[w.grad_fn], 0, label="deps[Add(w)]")
    check.equal(deps[v.grad_fn], 2, label="deps[Add(v)] (fed by w and u*v)")
    check.equal(deps[u.grad_fn], 2, label="deps[Mul(u)] (fed by u*v and v)")
    check.equal(deps[a._grad_accumulator], 2, label="deps[acc_a] (fed by u and v)")
    check.equal(deps[b._grad_accumulator], 1, label="deps[acc_b] (fed by u)")

    # Subgraph restriction with needed set.
    needed = {w.grad_fn, v.grad_fn}
    deps_sub = nb.compute_dependencies([w.grad_fn], needed=needed)
    check.equal(set(deps_sub.keys()), needed, label="compute_dependencies needed filter keys")
    check.equal(deps_sub[w.grad_fn], 0, label="restricted deps[w]")
    check.equal(deps_sub[v.grad_fn], 1, label="restricted deps[v] (only direct edge from w)")


@case("10,000-node scalar chain completes iteratively with no RecursionError", public=True)
def ten_thousand_node_chain(ctx):
    nb = ctx.solution
    x = nb.tensor(0.5, dtype=dd.float64, requires_grad=True)
    y = x
    for _ in range(10_000):
        y = y + 1.0
    y.backward()
    check.allclose(
        np.asarray(y.item(), dtype=np.float64),
        np.asarray(10000.5, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="10,000-node chain forward value",
    )
    check.that(x.grad is not None, "10,000-node chain x.grad must not be None")
    check.allclose(
        np.asarray(x.grad.item(), dtype=np.float64),
        np.asarray(1.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="10,000-node chain x.grad",
    )


@case("newest-first scheduling holds regardless of operand edge order")
def newest_first_order_both_operand_orders(ctx):
    # Catches both min-heap (oldest-first) and Engine.backward still calling _run_topo.
    nb = ctx.solution
    for swap in (False, True):
        a = nb.tensor([1.5, -2.0], dtype=dd.float64, requires_grad=True)
        b = nb.tensor([0.5, 3.0], dtype=dd.float64, requires_grad=True)
        older = a * 2.0  # lower sequence_nr
        newer = b * 5.0  # higher sequence_nr
        z = (newer + older).sum() if swap else (older + newer).sum()

        order = []
        for tag, node in [("older", older.grad_fn), ("newer", newer.grad_fn)]:
            orig = node.apply

            def _wrap(name, fn, log=order):
                def _spy(*args):
                    log.append(name)
                    return fn(*args)

                return _spy

            node.apply = _wrap(tag, orig)

        z.backward()
        check.equal(
            order,
            ["newer", "older"],
            label=f"execution order with swap={swap} (newest sequence_nr must run first)",
        )
        check.allclose(
            np.asarray(a.grad.tolist(), dtype=np.float64),
            np.asarray([2.0, 2.0], dtype=np.float64),
            rtol=1e-9,
            atol=1e-9,
            label=f"a.grad with swap={swap}",
        )
        check.allclose(
            np.asarray(b.grad.tolist(), dtype=np.float64),
            np.asarray([5.0, 5.0], dtype=np.float64),
            rtol=1e-9,
            atol=1e-9,
            label=f"b.grad with swap={swap}",
        )


@case("multi-output split, unused slot, and None-grad diamond propagation")
def multi_output_and_none_grad_propagation(ctx):
    nb = ctx.solution

    # 1. Direct backward on split output_nr=1 only (slot 0 stays None).
    x_v = [[1.0, -2.0, 3.0, 0.5], [2.0, 4.0, -1.0, 1.5]]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    _p0, p1 = x.split(2, dim=1)
    (p1 * 3.0).sum().backward()

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    _, pt1 = xt.split(2, dim=1)
    (pt1 * 3.0).sum().backward()
    _assert_grad_close(x.grad, xt.grad, "x.grad from split output_nr=1 only")

    # 2. Both split outputs feeding different consumers -> single SplitBackward execution.
    x2 = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    q0, q1 = x2.split(2, dim=1)
    split_node = q0.grad_fn
    calls = []
    orig = split_node.apply

    def _spy(*args):
        calls.append(args)
        return orig(*args)

    split_node.apply = _spy
    ((q0 * 2.0).sum() + (q1 * -4.0).sum()).backward()
    check.equal(len(calls), 1, label="SplitBackward apply call count with both outputs used")

    xt2 = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    qt0, qt1 = xt2.split(2, dim=1)
    ((qt0 * 2.0).sum() + (qt1 * -4.0).sum()).backward()
    _assert_grad_close(x2.grad, xt2.grad, "x.grad from both split outputs")

    # 3. Diamond where one branch returns None gradient and the other returns real gradient.
    class DropFirst(nb.Function):
        @staticmethod
        def forward(fctx, u, v):
            return nb.Tensor(v.data.clone())

        @staticmethod
        def backward(fctx, g):
            return None, g

    a = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
    h = a * 2.0
    out = (DropFirst.apply(h, a) + h * 3.0).sum()
    out.backward()
    # From DropFirst: grad wrt a is 1.0, grad wrt h is None. From h * 3.0: grad wrt h is 3.0 -> wrt a is 6.0.
    check.allclose(
        np.asarray(a.grad.tolist(), dtype=np.float64),
        np.asarray([7.0, 7.0, 7.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="a.grad when one diamond edge returns None",
    )

    # 4. Intermediate node receiving all-None grads must still decrement deps of its children.
    a2 = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
    h2 = a2 * 2.0
    u2 = h2 + 1.0  # u2.grad_fn receives only None from DropFirst and must propagate zero-dep completion to h2
    out2 = (DropFirst.apply(u2, a2) + h2 * 3.0).sum()
    out2.backward()
    check.allclose(
        np.asarray(a2.grad.tolist(), dtype=np.float64),
        np.asarray([7.0, 7.0, 7.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="a.grad when an intermediate node receives all-None grads",
    )


@case("central sum_to_size un-broadcasting and accumulate_grad flag")
def broadcast_and_accumulate_grad_flag(ctx):
    nb = ctx.solution
    a_v = ctx.randn(2, 3, 4).astype(np.float64).tolist()
    b_v = ctx.randn(1, 4).astype(np.float64).tolist()
    c_v = ctx.randn(3, 1).astype(np.float64).tolist()

    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    c = nb.tensor(c_v, dtype=dd.float64, requires_grad=True)
    loss = ((a + b) * c).sum()
    loss.backward()

    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    ct = torch.tensor(c_v, dtype=torch.float64, requires_grad=True)
    ((at + bt) * ct).sum().backward()

    _assert_grad_close(a.grad, at.grad, "broadcast a.grad (2,3,4)")
    _assert_grad_close(b.grad, bt.grad, "broadcast b.grad (1,4)")
    _assert_grad_close(c.grad, ct.grad, "broadcast c.grad (3,1)")

    # accumulate_grad=False skips leaf .grad mutation.
    w = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = (w * w).sum()
    nb.Engine.backward([y], [nb.ones_like(y)], accumulate_grad=False)
    check.that(
        w.grad is None,
        f"Engine.backward(..., accumulate_grad=False) must leave w.grad as None, got {w.grad!r}",
    )


@case("_grad_enabled is restored when a node raises an exception")
def grad_enabled_restored_on_exception(ctx):
    nb = ctx.solution

    class FailingOp(nb.Function):
        @staticmethod
        def forward(fctx, x):
            return nb.Tensor(x.data.clone())

        @staticmethod
        def backward(fctx, g):
            raise ValueError("intentional backward failure")

    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y = FailingOp.apply(x).sum()

    nb._grad_enabled = True
    check.raises(ValueError, y.backward, label="FailingOp backward")
    check.that(
        nb._grad_enabled is True,
        f"_grad_enabled must be restored to True after an exception in backward, got {nb._grad_enabled}",
    )

    # Also verify False -> False restoration.
    x2 = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y2 = FailingOp.apply(x2).sum()
    nb._grad_enabled = False
    try:
        check.raises(ValueError, y2.backward, label="FailingOp backward with _grad_enabled=False")
        check.that(
            nb._grad_enabled is False,
            f"_grad_enabled must be restored to False after exception, got {nb._grad_enabled}",
        )
    finally:
        nb._grad_enabled = True


@case("dependency count gates execution even when sequence_nr is out of order or roots overlap")
def dependency_gate_and_overlapping_roots(ctx):
    nb = ctx.solution

    # 1. Shared child has higher sequence_nr than one consumer (e.g. cross-thread sequence numbers).
    # ReadyQueue alone cannot enforce topological order; deps[child] == 0 must gate pushing.
    a = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    shared = a * 2.0
    branch_old = shared * 3.0
    branch_new = shared * 5.0
    out = branch_old + branch_new

    shared.grad_fn.sequence_nr = 100
    branch_old.grad_fn.sequence_nr = 10
    branch_new.grad_fn.sequence_nr = 200
    out.grad_fn.sequence_nr = 300

    seen_shared = []
    orig_apply = shared.grad_fn.apply

    def _spy(g):
        seen_shared.append(g.item())
        return orig_apply(g)

    shared.grad_fn.apply = _spy
    out.backward()

    check.equal(
        len(seen_shared),
        1,
        label="shared node apply call count (must wait for deps == 0 even when sequence_nr is higher)",
    )
    check.allclose(
        np.asarray(seen_shared, dtype=np.float64),
        np.asarray([8.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="summed gradient arriving at shared node (3 + 5 = 8)",
    )
    check.allclose(
        np.asarray(a.grad.item(), dtype=np.float64),
        np.asarray(16.0, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="a.grad with out-of-order sequence_nr",
    )

    # 2. Overlapping roots: out depends on u, and both [u, out] are passed as roots.
    # deps[u.grad_fn] == 1, so u must wait for out before running once with summed grad.
    x = nb.tensor([1.0, -2.0, 3.0], dtype=dd.float64, requires_grad=True)
    u = x * 2.0
    out2 = u * 3.0
    u_calls = []
    orig_u = u.grad_fn.apply

    def _spy_u(g):
        u_calls.append(g.tolist())
        return orig_u(g)

    u.grad_fn.apply = _spy_u
    nb.Engine.backward(
        [u, out2],
        [nb.tensor([1.0, 1.0, 1.0], dtype=dd.float64), nb.tensor([2.0, 2.0, 2.0], dtype=dd.float64)],
    )
    check.equal(
        len(u_calls),
        1,
        label="ancestor root u.grad_fn apply call count (deps == 1, must wait for out2)",
    )
    check.allclose(
        np.asarray(x.grad.tolist(), dtype=np.float64),
        np.asarray([14.0, 14.0, 14.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="x.grad with overlapping roots [u, out2]",
    )

    # 3. Duplicate roots [y, y] (and shared child with older sibling z) must push y only once.
    x_d = nb.tensor([1.0, -2.0], dtype=dd.float64, requires_grad=True)
    h_d = x_d * 2.0
    z_d = h_d * 5.0
    y_d = h_d * 3.0
    # Give h_d higher sequence_nr than z_d so a duplicate push of y_d would prematurely run h_d before z_d!
    z_d.grad_fn.sequence_nr = 10
    h_d.grad_fn.sequence_nr = 100
    y_d.grad_fn.sequence_nr = 200
    y_calls = []
    orig_y = y_d.grad_fn.apply

    def _spy_y(g):
        y_calls.append(g.tolist())
        return orig_y(g)

    y_d.grad_fn.apply = _spy_y
    g1 = nb.tensor([1.0, 2.0], dtype=dd.float64)
    g2 = nb.tensor([3.0, 4.0], dtype=dd.float64)
    g3 = nb.tensor([2.0, -1.0], dtype=dd.float64)
    nb.Engine.backward([y_d, y_d, z_d], [g1, g2, g3])
    check.equal(len(y_calls), 1, label="duplicate root y.grad_fn.apply must run once")
    check.allclose(
        np.asarray(y_calls[0], dtype=np.float64),
        np.asarray([4.0, 6.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="duplicate root y.grad_fn receives summed g1 + g2",
    )
    # Expected x_d.grad = 2 * (3 * (g1 + g2) + 5 * g3) = 2 * ([12, 18] + [10, -5]) = [44, 26].
    check.allclose(
        np.asarray(x_d.grad.tolist(), dtype=np.float64),
        np.asarray([44.0, 26.0], dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="x.grad with duplicate roots [y, y, z] sharing child h",
    )


@case("create_graph toggles _grad_enabled and hand-off paths (inputs, _hooks) raise or complete")
def create_graph_and_handoff_paths(ctx):
    nb = ctx.solution

    # 1. Engine.backward(..., create_graph=True) enables _grad_enabled inside apply and restores it.
    observed = []

    class ProbeGradMode(nb.Function):
        @staticmethod
        def forward(fctx, x):
            return nb.Tensor(x.data.clone())

        @staticmethod
        def backward(fctx, g):
            observed.append(nb._grad_enabled)
            return g

    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y = ProbeGradMode.apply(x).sum()
    nb._grad_enabled = False
    try:
        nb.Engine.backward([y], [nb.ones_like(y)], create_graph=True, accumulate_grad=False)
        check.equal(
            observed,
            [True],
            label="_grad_enabled inside node.apply when create_graph=True",
        )
        check.that(
            nb._grad_enabled is False,
            f"_grad_enabled must be restored to False after create_graph=True, got {nb._grad_enabled}",
        )
    finally:
        nb._grad_enabled = True

    # 2. inputs is not None hand-off: accepts bare NotImplementedError (before nabla-grad-function)
    #    or the completed captured gradient dict (from nabla-grad-function onward).
    x_in = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y_in = (x_in * x_in).sum()
    try:
        res = nb.Engine.backward([y_in], [nb.ones_like(y_in)], inputs=[x_in], accumulate_grad=False)
    except NotImplementedError as exc:
        check.that(not exc.args, "inputs hand-off should raise bare NotImplementedError")
    else:
        check.that(
            isinstance(res, dict) and 0 in res,
            f"completed inputs path must return captured dict containing index 0, got {res!r}",
        )
        _assert_grad_close(
            res[0],
            torch.tensor([4.0, 6.0], dtype=torch.float64),
            "completed inputs hand-off gradient",
        )

    # 3. Non-empty node._hooks hand-off: accepts bare NotImplementedError (before nabla-hooks)
    #    or the completed hook-transformed gradient (from nabla-hooks onward).
    class _DummyHandle:
        def __init__(self, fn):
            self.hook = fn

    x_hk = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y_hk = (x_hk * 3.0).sum()
    x_hk._grad_accumulator._hooks[0] = [_DummyHandle(lambda g: g * 2.0)]
    try:
        y_hk.backward()
    except NotImplementedError as exc:
        check.that(not exc.args, "_hooks hand-off should raise bare NotImplementedError")
    else:
        _assert_grad_close(
            x_hk.grad,
            torch.tensor([6.0, 6.0], dtype=torch.float64),
            "completed _hooks hand-off gradient (doubled by hook)",
        )


@case("random broadcast DAGs match PyTorch 2.15 in float64")
def random_dags_match_pytorch(ctx):
    nb = ctx.solution

    def prop(rng):
        a_v = rng.normal(size=(2, 3, 4)).tolist()
        b_v = rng.normal(size=(1, 3, 4)).tolist()
        c_v = rng.normal(size=(2, 1, 4)).tolist()

        a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
        b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
        c = nb.tensor(c_v, dtype=dd.float64, requires_grad=True)
        h1 = a * b + c
        h2 = (h1 + a) * (b - c)
        h3 = h1 * h2 + h1.sum(dim=2, keepdim=True)
        loss = (h3 * h3).mean()
        loss.backward()

        at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
        bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
        ct = torch.tensor(c_v, dtype=torch.float64, requires_grad=True)
        ht1 = at * bt + ct
        ht2 = (ht1 + at) * (bt - ct)
        ht3 = ht1 * ht2 + ht1.sum(dim=2, keepdim=True)
        (ht3 * ht3).mean().backward()

        _assert_grad_close(a.grad, at.grad, "random DAG a.grad")
        _assert_grad_close(b.grad, bt.grad, "random DAG b.grad")
        _assert_grad_close(c.grad, ct.grad, "random DAG c.grad")

    check.forall(prop, trials=8)
