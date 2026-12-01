"""Tests for nabla-version-counters, a lesson of the chain `nabla`."""

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_grad_close(got_grad, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor gradient against a torch.Tensor gradient."""
    check.that(got_grad is not None, f"{label}: expected a Tensor gradient, got None")
    check.equal(got_grad.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got_grad.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _assert_stale_error(fn, label):
    """Assert fn() raises RuntimeError mentioning inplace modification / version mismatch."""
    try:
        fn()
    except RuntimeError as exc:
        msg = str(exc).lower()
        check.that(
            "inplace" in msg or "version" in msg,
            f"{label}: expected stale-version RuntimeError mentioning 'inplace' or 'version', got: {exc}",
        )
        return
    check.that(False, f"{label}: expected RuntimeError for stale saved tensor, but call succeeded")


@case("worked example: valid non-leaf in-place chain and stale exp() detection", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # Part 1: valid non-leaf in-place chain x + 1 -> add_(2) -> mul_(z).
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    z = nb.tensor([4.0, 5.0], dtype=dd.float64, requires_grad=True)
    y = x + 1.0
    fn0 = y.grad_fn
    ret1 = y.add_(2.0)
    check.that(ret1 is y, "add_ must return self")
    check.that(y.grad_fn is not fn0, "add_ on tracked non-leaf must replace y.grad_fn")
    check.equal(y.data._version, 1, label="y version after add_")

    fn1 = y.grad_fn
    ret2 = y.mul_(z)
    check.that(ret2 is y, "mul_ must return self")
    check.that(y.grad_fn is not fn1, "mul_ on tracked non-leaf must replace y.grad_fn")
    check.equal(y.data._version, 2, label="y version after mul_")
    y.sum().backward()

    xt = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    zt = torch.tensor([4.0, 5.0], dtype=torch.float64, requires_grad=True)
    yt = xt + 1.0
    yt.add_(2.0)
    yt.mul_(zt)
    yt.sum().backward()
    _assert_grad_close(x.grad, xt.grad, "worked example x.grad")
    _assert_grad_close(z.grad, zt.grad, "worked example z.grad")

    # Part 2: stale saved tensor via y = w.exp(); y.add_(1.0).
    w = nb.tensor([0.0, 1.0], dtype=dd.float64, requires_grad=True)
    e = w.exp()
    check.equal(e.data._version, 0, label="e version before add_")
    e.add_(1.0)
    check.equal(e.data._version, 1, label="e version after add_")
    _assert_stale_error(lambda: e.sum().backward(), "w.exp() then e.add_(1.0)")


@case("leaf in-place refusal under grad mode vs allowance under no_grad()", public=True)
def leaf_refusal_and_no_grad(ctx):
    nb = ctx.solution
    x = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    other = nb.tensor([0.5, 0.5, 0.5], dtype=dd.float64)

    for op_name, op in [
        ("add_", lambda: x.add_(1.0)),
        ("mul_", lambda: x.mul_(2.0)),
        ("fill_", lambda: x.fill_(0.0)),
        ("zero_", lambda: x.zero_()),
        ("copy_", lambda: x.copy_(other)),
        ("sub_", lambda: x.sub_(1.0)),
        ("div_", lambda: x.div_(2.0)),
        ("+=", lambda: x.__iadd__(1.0)),
        ("*=", lambda: x.__imul__(2.0)),
    ]:
        try:
            op()
            check.that(False, f"{op_name} on leaf with requires_grad=True must raise RuntimeError")
        except RuntimeError as exc:
            check.that(
                "leaf" in str(exc).lower(),
                f"{op_name} leaf error should mention 'leaf', got: {exc}",
            )
    check.equal(x.data._version, 0, label="failed leaf in-place must not mutate storage")

    # Inside no_grad(): leaf in-place writes are allowed (optimizer step pattern).
    with nb.no_grad():
        check.that(x.add_(1.0) is x, "add_ inside no_grad must return self")
        check.that(x.mul_(2.0) is x, "mul_ inside no_grad must return self")
        check.that(x.copy_(other) is x, "copy_ inside no_grad must return self")
        check.that(x.fill_(3.0) is x, "fill_ inside no_grad must return self")
        check.that(x.zero_() is x, "zero_ inside no_grad must return self")
    check.allclose(
        np.asarray(x.tolist(), dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        rtol=1e-9,
        atol=1e-9,
        label="leaf values after no_grad updates",
    )

    # Leaf with requires_grad=False modified by tracked other turns into a tracked non-leaf.
    for op_name, op_nb, op_pt in [
        ("add_", lambda u, v: u.add_(v), lambda u, v: u.add_(v)),
        ("mul_", lambda u, v: u.mul_(v), lambda u, v: u.mul_(v)),
        ("copy_", lambda u, v: u.copy_(v), lambda u, v: u.copy_(v)),
    ]:
        a = nb.tensor([2.0, 3.0], dtype=dd.float64)
        b = nb.tensor([4.0, 5.0], dtype=dd.float64, requires_grad=True)
        ret = op_nb(a, b)
        check.that(
            ret is a and a.requires_grad is True and a.grad_fn is not None,
            f"non-grad leaf {op_name}(grad) must enable requires_grad and set grad_fn",
        )
        a.sum().backward()
        at = torch.tensor([2.0, 3.0], dtype=torch.float64)
        bt = torch.tensor([4.0, 5.0], dtype=torch.float64, requires_grad=True)
        op_pt(at, bt)
        at.sum().backward()
        _assert_grad_close(b.grad, bt.grad, f"non-grad leaf {op_name}(grad) b.grad")


@case("stale saved tensor caught through direct op, detach(), slice view, custom Function, and y.mul_(y)", public=True)
def stale_version_detection(ctx):
    nb = ctx.solution

    # 1. Direct in-place on tensor saved by MulBackward.
    a = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
    b = a * 2.0
    c = b * b
    b.add_(1.0)
    _assert_stale_error(lambda: c.sum().backward(), "direct mutation on MulBackward saved tensor")

    # 2. Mutation through detach() sharing the same dyad.Storage.
    w = nb.tensor([0.5, 1.5, -0.5], dtype=dd.float64, requires_grad=True)
    e = w.exp()
    e.detach().add_(1.0)
    _assert_stale_error(lambda: e.sum().backward(), "mutation through detach() sharing storage")

    # 3. Mutation through a slice view sharing the same dyad.Storage.
    w2 = nb.tensor([[1.0, 2.0, 3.0], [0.5, -0.5, 1.5]], dtype=dd.float64, requires_grad=True)
    e2 = w2.exp()
    row_view = e2[0]
    row_view.add_(2.0)
    _assert_stale_error(lambda: e2.sum().backward(), "mutation through slice view sharing storage")

    # 4. Mutation on tensor saved by a custom Function.
    class SaveSquare(nb.Function):
        @staticmethod
        def forward(fctx, t):
            fctx.save_for_backward(t)
            return nb.Tensor(t.data * t.data)

        @staticmethod
        def backward(fctx, g):
            (t,) = fctx.saved_tensors
            return g * t * 2.0

    u = nb.tensor([1.5, -2.5], dtype=dd.float64, requires_grad=True)
    v = u + 1.0
    sq = SaveSquare.apply(v)
    v.add_(3.0)
    _assert_stale_error(lambda: sq.sum().backward(), "mutation on custom Function saved tensor")

    # 5. Self-aliasing y.mul_(y) and y.div_(y) match PyTorch's stale-version error.
    for name, fn in [("mul_", lambda t: t.mul_(t)), ("div_", lambda t: t.div_(t))]:
        p = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        q = p + 1.0
        fn(q)
        _assert_stale_error(lambda q=q: q.sum().backward(), f"self-aliasing q.{name}(q)")


@case("valid non-leaf in-place arithmetic (add_, mul_, sub_, div_, augmented ops) matches PyTorch and gradcheck", public=True)
def non_leaf_inplace_arithmetic(ctx):
    nb = ctx.solution
    x_v = [[1.5, -2.0, 0.5], [2.5, 1.0, -1.5]]
    z_v = [[0.5, 1.5, -1.0], [-0.5, 2.0, 0.25]]
    b_v = [[2.0, -1.0, 3.0]]  # broadcastable (1, 3) into (2, 3)
    weight_v = [[1.0, 2.0, -0.5], [0.25, -1.5, 3.0]]

    for name, op_nb, op_pt in [
        ("add_", lambda y, z: y.add_(z), lambda y, z: y.add_(z)),
        ("sub_", lambda y, z: y.sub_(z), lambda y, z: y.sub_(z)),
        ("mul_", lambda y, z: y.mul_(z), lambda y, z: y.mul_(z)),
        ("div_", lambda y, z: y.div_(z), lambda y, z: y.div_(z)),
        ("+=", lambda y, z: y.__iadd__(z), lambda y, z: y.__iadd__(z)),
        ("-=", lambda y, z: y.__isub__(z), lambda y, z: y.__isub__(z)),
        ("*=", lambda y, z: y.__imul__(z), lambda y, z: y.__imul__(z)),
        ("/=", lambda y, z: y.__itruediv__(z), lambda y, z: y.__itruediv__(z)),
    ]:
        for rhs_label, rhs_v in [("same-shape", z_v), ("broadcast", b_v)]:
            x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
            z = nb.tensor(rhs_v, dtype=dd.float64, requires_grad=True)
            y = x + 2.0
            old_fn = y.grad_fn
            ret = op_nb(y, z)
            check.that(ret is y, f"{name} ({rhs_label}) must return self")
            check.that(y.grad_fn is not old_fn, f"{name} ({rhs_label}) must replace y.grad_fn")
            (y * nb.tensor(weight_v, dtype=dd.float64)).sum().backward()

            xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
            zt = torch.tensor(rhs_v, dtype=torch.float64, requires_grad=True)
            yt = xt + 2.0
            op_pt(yt, zt)
            (yt * torch.tensor(weight_v, dtype=torch.float64)).sum().backward()

            _assert_grad_close(x.grad, xt.grad, f"{name} ({rhs_label}) x.grad")
            _assert_grad_close(z.grad, zt.grad, f"{name} ({rhs_label}) z.grad")

    # Verify gradcheck on composed non-leaf in-place function.
    def inplace_fn(a, b):
        h = a + 1.5
        h.add_(b)
        h.mul_(b + 2.0)
        return (h * nb.tensor(weight_v, dtype=dd.float64)).sum()

    check.that(
        nb.gradcheck(
            inplace_fn,
            (
                nb.tensor(x_v, dtype=dd.float64, requires_grad=True),
                nb.tensor(z_v, dtype=dd.float64, requires_grad=True),
            ),
        ),
        "gradcheck must pass on composed non-leaf in-place ops",
    )

    # In-place add_, mul_, copy_ on a multi-output split slice with output_nr == 1 must reset output_nr to 0.
    for op_name, op_nb, op_pt in [
        ("add_", lambda p, r: p.add_(r), lambda p, r: p + r),
        ("mul_", lambda p, r: p.mul_(r), lambda p, r: p * r),
        ("copy_", lambda p, r: p.copy_(r), lambda p, r: p * 0.0 + r),
    ]:
        xs = nb.tensor([1.0, 2.0, 3.0, 4.0], dtype=dd.float64, requires_grad=True)
        rs = nb.tensor([5.0, -2.0], dtype=dd.float64, requires_grad=True)
        _, p1 = xs.split(2)
        check.equal(p1.output_nr, 1, label=f"initial p1.output_nr before {op_name}")
        op_nb(p1, rs)
        check.equal(p1.output_nr, 0, label=f"p1.output_nr must reset to 0 after {op_name}")
        (p1 * 3.0).sum().backward()

        xst = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
        rst = torch.tensor([5.0, -2.0], dtype=torch.float64, requires_grad=True)
        _, p1t = xst.split(2)
        out_pt = op_pt(p1t, rst)
        (out_pt * 3.0).sum().backward()
        _assert_grad_close(xs.grad, xst.grad, f"split output_nr=1 {op_name} x.grad")
        _assert_grad_close(rs.grad, rst.grad, f"split output_nr=1 {op_name} rhs.grad")


@case("fill_, zero_, and copy_ rewire grad_fn, zero prior gradient, route copy_ grad to src, and catch stale saves")
def fill_zero_copy_semantics(ctx):
    nb = ctx.solution
    x_v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    w_v = [[2.0, -1.0, 0.5], [1.5, 3.0, -2.0]]

    # 1. fill_ with scalar and 0-d Tensor, and zero_.
    for name, fn_nb, fn_pt in [
        ("fill_(3.5)", lambda y: y.fill_(3.5), lambda y: y.fill_(3.5)),
        ("fill_(0d-tensor)", lambda y: y.fill_(nb.tensor(-2.5, dtype=dd.float64)), lambda y: y.fill_(-2.5)),
        ("zero_()", lambda y: y.zero_(), lambda y: y.zero_()),
    ]:
        x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
        y = x * 2.0
        old_fn = y.grad_fn
        ret = fn_nb(y)
        check.that(ret is y, f"{name} must return self")
        check.that(y.grad_fn is not old_fn, f"{name} must replace y.grad_fn with FillBackward")
        (y * nb.tensor(w_v, dtype=dd.float64)).sum().backward()

        xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
        yt = xt * 2.0
        fn_pt(yt)
        (yt * torch.tensor(w_v, dtype=torch.float64)).sum().backward()
        _assert_grad_close(x.grad, xt.grad, f"{name} x.grad (must be all zeros)")

    # 2. copy_ from same-shape and broadcast src.
    for rhs_label, src_v in [
        ("same-shape", [[7.0, -3.0, 2.0], [0.5, 1.5, -4.0]]),
        ("broadcast", [[10.0, 20.0, 30.0]]),
    ]:
        x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
        src = nb.tensor(src_v, dtype=dd.float64, requires_grad=True)
        y = x + 1.0
        old_fn = y.grad_fn
        ret = y.copy_(src)
        check.that(ret is y, f"copy_ ({rhs_label}) must return self")
        check.that(y.grad_fn is not old_fn, f"copy_ ({rhs_label}) must replace y.grad_fn with CopyBackward")
        (y * nb.tensor(w_v, dtype=dd.float64)).sum().backward()

        xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
        srct = torch.tensor(src_v, dtype=torch.float64, requires_grad=True)
        yt = xt + 1.0
        yt.copy_(srct)
        (yt * torch.tensor(w_v, dtype=torch.float64)).sum().backward()
        _assert_grad_close(x.grad, xt.grad, f"copy_ ({rhs_label}) x.grad (must be zeros)")
        _assert_grad_close(src.grad, srct.grad, f"copy_ ({rhs_label}) src.grad")

    # 3. fill_ and copy_ on a saved exp() output still catch stale version during backward.
    for op_name, mutate in [
        ("fill_", lambda t: t.fill_(3.0)),
        ("copy_", lambda t: t.copy_(nb.tensor([5.0, 6.0], dtype=dd.float64, requires_grad=True))),
    ]:
        a = nb.tensor([0.5, 1.0], dtype=dd.float64, requires_grad=True)
        e = a.exp()
        mutate(e)
        _assert_stale_error(lambda e=e: e.sum().backward(), f"exp() then {op_name}")


@case("mul_ snapshots pre-mutation self so other's gradient uses pre-mutation values")
def mul_pre_mutation_snapshot(ctx):
    nb = ctx.solution
    x_v = [2.0, -3.0, 5.0]
    z_v = [7.0, 4.0, -2.0]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    z = nb.tensor(z_v, dtype=dd.float64, requires_grad=True)
    y = x + 1.0  # pre-mutation y = [3.0, -2.0, 6.0]
    y.mul_(z)  # post-mutation y = [21.0, -8.0, -12.0]
    y.sum().backward()

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    zt = torch.tensor(z_v, dtype=torch.float64, requires_grad=True)
    yt = xt + 1.0
    yt.mul_(zt)
    yt.sum().backward()

    _assert_grad_close(x.grad, xt.grad, "mul_ x.grad")
    _assert_grad_close(z.grad, zt.grad, "mul_ z.grad (must use pre-mutation y, not post-mutation y*z)")


@case("Node.saved_tensors preserves freed-graph check and None placeholders alongside version check")
def saved_tensors_freed_and_none(ctx):
    nb = ctx.solution
    node = nb.Node()
    t = nb.tensor([1.0, 2.0], dtype=dd.float64)
    node.save_for_backward(t, None)
    s0, s1 = node.saved_tensors
    check.that(s0 is t and s1 is None, "saved_tensors must return saved Tensor and None placeholder")

    node.release_variables()
    try:
        _ = node.saved_tensors
        check.that(False, "accessing saved_tensors after release_variables must raise RuntimeError")
    except RuntimeError as exc:
        msg = str(exc).lower()
        check.that(
            "second time" in msg or "freed" in msg,
            f"freed saved_tensors error should mention 'second time' or 'freed', got: {exc}",
        )


@case("in-place mutation on non-leaf inside no_grad() still bumps version without rewiring grad_fn")
def non_leaf_inplace_inside_no_grad(ctx):
    nb = ctx.solution
    # Case 1: saved exp() output mutated under no_grad -> still caught by version counter!
    w = nb.tensor([0.5, 1.5], dtype=dd.float64, requires_grad=True)
    e = w.exp()
    orig_fn = e.grad_fn
    with nb.no_grad():
        e.add_(1.0)
    check.that(e.grad_fn is orig_fn, "in-place under no_grad must not replace grad_fn")
    check.equal(e.data._version, 1, label="in-place under no_grad must still bump Storage._version")
    _assert_stale_error(lambda: e.sum().backward(), "exp() mutated under no_grad()")

    # Case 2: stateless add output mutated under no_grad -> grad_fn stays intact and backward succeeds.
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = a + 1.0
    fn_y = y.grad_fn
    with nb.no_grad():
        y.add_(5.0)
    check.that(y.grad_fn is fn_y, "stateless add under no_grad keeps grad_fn")
    y.sum().backward()
    _assert_grad_close(a.grad, torch.ones(2, dtype=torch.float64), "stateless add after no_grad add_")


@case("seeded random 2D/3D non-leaf in-place chains match PyTorch 2.15")
def seeded_random_inplace_chains(ctx):
    nb = ctx.solution
    for shape in [(2, 3), (2, 1, 3)]:
        x_np = ctx.rng.normal(size=shape).astype(np.float64)
        z_np = (ctx.rng.normal(size=shape) + 2.5).astype(np.float64)
        w_np = ctx.rng.normal(size=shape).astype(np.float64)
        c_np = ctx.rng.normal(size=shape).astype(np.float64)

        x = nb.tensor(x_np.tolist(), dtype=dd.float64, requires_grad=True)
        z = nb.tensor(z_np.tolist(), dtype=dd.float64, requires_grad=True)
        c = nb.tensor(c_np.tolist(), dtype=dd.float64, requires_grad=True)
        y = x + 1.25
        y.add_(z)
        y.mul_(c)
        y.sub_(0.5)
        y.div_(z + 5.0)
        (y * nb.tensor(w_np.tolist(), dtype=dd.float64)).sum().backward()

        xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        zt = torch.tensor(z_np, dtype=torch.float64, requires_grad=True)
        ct = torch.tensor(c_np, dtype=torch.float64, requires_grad=True)
        yt = xt + 1.25
        yt.add_(zt)
        yt.mul_(ct)
        yt.sub_(0.5)
        yt.div_(zt + 5.0)
        (yt * torch.tensor(w_np, dtype=torch.float64)).sum().backward()

        _assert_grad_close(x.grad, xt.grad, f"random chain {shape} x.grad")
        _assert_grad_close(z.grad, zt.grad, f"random chain {shape} z.grad")
        _assert_grad_close(c.grad, ct.grad, f"random chain {shape} c.grad")
