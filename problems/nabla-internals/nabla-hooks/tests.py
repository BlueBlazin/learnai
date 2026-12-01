"""Tests for nabla-hooks, a lesson of the chain `nabla`."""

import random

import numpy as np
import torch

import dyad as dd
from learnai.judge import case, check


def _assert_close_torch(got, expected_torch, label, *, rtol=1e-9, atol=1e-9):
    """Compare a nabla.Tensor against a torch.Tensor in float64."""
    check.that(got is not None, f"{label}: expected a Tensor, got None")
    check.equal(got.shape, tuple(expected_torch.shape), label=f"{label} shape")
    got_arr = np.asarray(got.tolist(), dtype=np.float64)
    exp_arr = expected_torch.detach().cpu().numpy().astype(np.float64)
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


@case("verification table: hook order, retain_grad, remove, split slot isolation, and errors", public=True)
def verification_table(ctx):
    nb = ctx.solution

    # 1. Replacement hook followed by observer hook returning None.
    x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    y = x * 3.0
    log = []
    y.register_hook(lambda g: (log.append(g.tolist()), g * 10.0)[1])
    y.register_hook(lambda g: log.append(("seen", g.tolist())))
    y.sum().backward()
    check.equal(log, [[1.0, 1.0], ("seen", [10.0, 10.0])], label="hook call log")
    _assert_close_torch(x.grad, torch.tensor([30.0, 30.0], dtype=torch.float64), "x.grad after hook")

    # 2. retain_grad registered BEFORE a modifying hook still records post-hook gradient.
    u = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    v = u * 2.0
    v.retain_grad()
    v.register_hook(lambda g: g * 10.0)
    (v ** 2).sum().backward()
    _assert_close_torch(v.grad, torch.tensor([80.0, 120.0], dtype=torch.float64), "v.grad after hook")
    _assert_close_torch(u.grad, torch.tensor([160.0, 240.0], dtype=torch.float64), "u.grad after hook")

    # 3. Leaf hook + idempotent handle.remove().
    a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    h = a.register_hook(lambda g: g * 10.0)
    (a * 3.0).sum().backward()
    _assert_close_torch(a.grad, torch.tensor([30.0, 30.0], dtype=torch.float64), "a.grad before remove")
    h.remove()
    h.remove()
    a.grad = None
    (a * 3.0).sum().backward()
    _assert_close_torch(a.grad, torch.tensor([3.0, 3.0], dtype=torch.float64), "a.grad after remove")

    # 4. Multi-output slot isolation on split.
    s = nb.tensor([1.0, 2.0, 3.0, 4.0], dtype=dd.float64, requires_grad=True)
    p, q = s.split(2)
    p.register_hook(lambda g: g * 10.0)
    (p.sum() + q.sum()).backward()
    _assert_close_torch(
        s.grad, torch.tensor([10.0, 10.0, 1.0, 1.0], dtype=torch.float64), "split slot 0 hook"
    )

    # 5. Validation errors.
    no_g = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=False)
    check.raises(RuntimeError, no_g.register_hook, lambda g: g, label="register_hook on requires_grad=False")
    check.raises(RuntimeError, no_g.retain_grad, label="retain_grad on requires_grad=False")

    bad_type = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    bad_type.register_hook(lambda g: 42)
    check.raises(TypeError, lambda: bad_type.sum().backward(), label="hook returning int")

    bad_shape = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    bad_shape.register_hook(lambda g: g.sum())
    check.raises(RuntimeError, lambda: bad_shape.sum().backward(), label="hook returning wrong shape")

    bad_dtype = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    bad_dtype.register_hook(lambda g: nb.tensor(g.data.to(dd.float32)))
    check.raises(RuntimeError, lambda: bad_dtype.sum().backward(), label="hook returning wrong dtype")


@case("non-commuting hook order and self-removal during backward", public=True)
def hook_order_and_self_removal(ctx):
    nb = ctx.solution

    # Non-commuting hooks: (g * 2) + 5 vs (g + 5) * 2.
    x = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = x * 1.0
    y.register_hook(lambda g: g * 2.0)
    y.register_hook(lambda g: g + 5.0)
    y.sum().backward()

    xt = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    yt = xt * 1.0
    yt.register_hook(lambda g: g * 2.0)
    yt.register_hook(lambda g: g + 5.0)
    yt.sum().backward()
    _assert_close_torch(x.grad, xt.grad, "FIFO non-commuting hooks (mul then add)")

    # Reverse registration order must yield the other composition.
    x2 = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y2 = x2 * 1.0
    y2.register_hook(lambda g: g + 5.0)
    y2.register_hook(lambda g: g * 2.0)
    y2.sum().backward()
    _assert_close_torch(
        x2.grad, torch.tensor([12.0, 12.0, 12.0], dtype=torch.float64), "FIFO non-commuting hooks (add then mul)"
    )

    # A hook that removes itself during execution must not cause the next hook to be skipped.
    z = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    fired = []
    box = {}

    def one_shot(g):
        fired.append("one_shot")
        box["h"].remove()
        return g * 3.0

    def second(g):
        fired.append("second")
        return g + 1.0

    box["h"] = z.register_hook(one_shot)
    z.register_hook(second)
    z.sum().backward()
    check.equal(fired, ["one_shot", "second"], label="hooks fired on 1st pass")
    _assert_close_torch(z.grad, torch.tensor([4.0, 4.0], dtype=torch.float64), "z.grad 1st pass")

    # Second pass: only `second` remains registered.
    fired.clear()
    z.grad = None
    z.sum().backward()
    check.equal(fired, ["second"], label="hooks fired on 2nd pass after self-remove")
    _assert_close_torch(z.grad, torch.tensor([2.0, 2.0], dtype=torch.float64), "z.grad 2nd pass")

    # A hook h1 removing a neighbor hook h2 during backward must follow PyTorch 2.15 snapshot semantics:
    # BOTH h1 and h2 fire on pass 1, and only h1 fires on pass 2.
    w = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
    wt = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    nb_fired, pt_fired = [], []
    nb_box, pt_box = {}, {}

    def h1_nb(g):
        nb_fired.append("h1")
        nb_box["h2"].remove()
        return g * 2.0

    def h2_nb(g):
        nb_fired.append("h2")
        return g + 3.0

    def h1_pt(g):
        pt_fired.append("h1")
        pt_box["h2"].remove()
        return g * 2.0

    def h2_pt(g):
        pt_fired.append("h2")
        return g + 3.0

    w.register_hook(h1_nb)
    nb_box["h2"] = w.register_hook(h2_nb)
    wt.register_hook(h1_pt)
    pt_box["h2"] = wt.register_hook(h2_pt)

    w.sum().backward()
    wt.sum().backward()
    check.equal(nb_fired, pt_fired, label="snapshot semantics pass 1: both h1 and h2 fire")
    _assert_close_torch(w.grad, wt.grad, "snapshot semantics pass 1 w.grad")

    nb_fired.clear()
    pt_fired.clear()
    w.grad = None
    wt.grad = None
    w.sum().backward()
    wt.sum().backward()
    check.equal(nb_fired, pt_fired, label="snapshot semantics pass 2: only h1 fires")
    _assert_close_torch(w.grad, wt.grad, "snapshot semantics pass 2 w.grad")


@case("leaf hooks, selective remove, and root non-leaf hooks", public=True)
def leaf_selective_remove_and_root(ctx):
    nb = ctx.solution

    # Direct backward on a leaf tensor with two hooks, then selectively remove the first.
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    h1 = x.register_hook(lambda g: g * 5.0)
    h2 = x.register_hook(lambda g: g + 1.0)
    x.backward(nb.tensor([1.0, 2.0], dtype=dd.float64))
    _assert_close_torch(x.grad, torch.tensor([6.0, 11.0], dtype=torch.float64), "direct leaf backward")

    h1.remove()
    x.grad = None
    x.backward(nb.tensor([1.0, 2.0], dtype=dd.float64))
    _assert_close_torch(x.grad, torch.tensor([2.0, 3.0], dtype=torch.float64), "after removing h1 only")
    h2.remove()

    # Hook registered on the root non-leaf tensor of backward().
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    loss = (a * 2.0).sum()
    loss.register_hook(lambda g: g * 5.0)
    loss.backward()

    at = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    losst = (at * 2.0).sum()
    losst.register_hook(lambda g: g * 5.0)
    losst.backward()
    _assert_close_torch(a.grad, at.grad, "root non-leaf hook")


@case("retain_grad accumulation, idempotency, and leaf no-op", public=True)
def retain_grad_accumulation_and_idempotency(ctx):
    nb = ctx.solution

    # Repeated retain_grad() must be idempotent (never double-accumulate).
    x = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y = x * 2.0
    y.retain_grad()
    y.retain_grad()
    loss = (y ** 2).sum()
    loss.backward(retain_graph=True)

    xt = torch.tensor([2.0, -3.0], dtype=torch.float64, requires_grad=True)
    yt = xt * 2.0
    yt.retain_grad()
    yt.retain_grad()
    losst = (yt ** 2).sum()
    losst.backward(retain_graph=True)
    _assert_close_torch(y.grad, yt.grad, "y.grad after duplicate retain_grad()")
    check.that(y.grad.requires_grad is False, "retained y.grad must be detached when create_graph=False")

    # Second backward with retain_graph=True must accumulate into y.grad (not overwrite).
    loss.backward()
    losst.backward()
    _assert_close_torch(y.grad, yt.grad, "y.grad accumulated across two backward passes")
    _assert_close_torch(x.grad, xt.grad, "x.grad accumulated across two backward passes")

    # retain_grad with create_graph=False must clone grad on first write so a second pass's
    # in-place accumulation into y.grad does not mutate a gradient tensor observed on pass 1.
    x_iso = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y_iso = x_iso * 2.0
    captured = []
    y_iso.register_hook(lambda g: (captured.append(g), None)[1])
    y_iso.retain_grad()
    loss_iso = (y_iso ** 2).sum()
    loss_iso.backward(retain_graph=True)
    check.equal(len(captured), 1, label="observer hook saw pass 1 grad")
    g1_before = captured[0].tolist()
    loss_iso.backward()
    _assert_close_torch(
        captured[0],
        torch.tensor(g1_before, dtype=torch.float64),
        "pass 1 observed grad must not be mutated in place by pass 2 retain_grad accumulation",
    )

    # retain_grad on a leaf tensor is a no-op and does not double-accumulate leaf.grad.
    leaf = nb.tensor([4.0, 5.0], dtype=dd.float64, requires_grad=True)
    leaf.retain_grad()
    (leaf * 3.0).sum().backward()
    _assert_close_torch(leaf.grad, torch.tensor([3.0, 3.0], dtype=torch.float64), "leaf.grad after retain_grad()")


@case("retain_grad always captures post-hook gradient in both registration orders")
def retain_grad_ordering_both_ways(ctx):
    nb = ctx.solution

    for retain_first in (True, False):
        x = nb.tensor([[1.5, -2.0], [0.5, 3.0]], dtype=dd.float64, requires_grad=True)
        y = x * 2.0 + 1.0
        if retain_first:
            y.retain_grad()
            y.register_hook(lambda g: g * 3.0)
            y.register_hook(lambda g: g + 0.5)
        else:
            y.register_hook(lambda g: g * 3.0)
            y.register_hook(lambda g: g + 0.5)
            y.retain_grad()
        (y ** 2).sum().backward()

        xt = torch.tensor([[1.5, -2.0], [0.5, 3.0]], dtype=torch.float64, requires_grad=True)
        yt = xt * 2.0 + 1.0
        if retain_first:
            yt.retain_grad()
            yt.register_hook(lambda g: g * 3.0)
            yt.register_hook(lambda g: g + 0.5)
        else:
            yt.register_hook(lambda g: g * 3.0)
            yt.register_hook(lambda g: g + 0.5)
            yt.retain_grad()
        (yt ** 2).sum().backward()

        tag = "retain_first" if retain_first else "hook_first"
        _assert_close_torch(y.grad, yt.grad, f"y.grad ({tag})")
        _assert_close_torch(x.grad, xt.grad, f"x.grad ({tag})")


@case("hooks and retain_grad integrate with nabla.grad and create_graph=True")
def hooks_with_nabla_grad_and_create_graph(ctx):
    nb = ctx.solution

    # 1. Hook on intermediate node + create_graph=True for 2nd derivative.
    x = nb.tensor([2.0, -3.0, 1.5], dtype=dd.float64, requires_grad=True)
    y = x * x
    y.register_hook(lambda g: g * 3.0)
    (gx,) = nb.grad(y.sum(), x, create_graph=True)
    (gxx,) = nb.grad(gx.sum(), x)

    xt = torch.tensor([2.0, -3.0, 1.5], dtype=torch.float64, requires_grad=True)
    yt = xt * xt
    yt.register_hook(lambda g: g * 3.0)
    (gxt,) = torch.autograd.grad(yt.sum(), xt, create_graph=True)
    (gxxt,) = torch.autograd.grad(gxt.sum(), xt)
    _assert_close_torch(gx, gxt, "1st grad with hook and create_graph=True")
    _assert_close_torch(gxx, gxxt, "2nd grad through hook")

    # 2. Hook on target input (both non-leaf and leaf) of nabla.grad.
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    b = a * 2.0
    b.register_hook(lambda g: g * 7.0)
    (gb,) = nb.grad((b ** 2).sum(), b)
    at = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    bt = at * 2.0
    bt.register_hook(lambda g: g * 7.0)
    (gbt,) = torch.autograd.grad((bt ** 2).sum(), bt)
    _assert_close_torch(gb, gbt, "nabla.grad target non-leaf hook")

    c = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    c.register_hook(lambda g: g * 4.0)
    (gc,) = nb.grad((c ** 2).sum(), c)
    check.that(c.grad is None, "nabla.grad must not populate leaf.grad even with a leaf hook")
    _assert_close_torch(gc, torch.tensor([16.0, 24.0], dtype=torch.float64), "nabla.grad target leaf hook")

    # 3. retain_grad with create_graph=True makes y.grad differentiable and supports 2nd derivative.
    u = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    v = u * u
    v.retain_grad()
    loss = (v ** 2).sum()
    loss.backward(retain_graph=True, create_graph=True)
    check.that(v.grad is not None and v.grad.requires_grad is True, "v.grad must require grad under create_graph=True")
    (dv_du,) = nb.grad(v.grad.sum(), u)

    ut = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    vt = ut * ut
    vt.retain_grad()
    losst = (vt ** 2).sum()
    losst.backward(retain_graph=True, create_graph=True)
    (dv_dut,) = torch.autograd.grad(vt.grad.sum(), ut)
    _assert_close_torch(v.grad, vt.grad, "v.grad under create_graph=True")
    _assert_close_torch(dv_du, dv_dut, "d(v.grad)/du under create_graph=True")

    # Two consecutive backward(retain_graph=True, create_graph=True) passes must accumulate
    # differentiably into retained .grad (not overwrite).
    u2 = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    v2 = u2 * u2
    v2.retain_grad()
    loss2 = (v2 ** 2).sum()
    loss2.backward(retain_graph=True, create_graph=True)
    loss2.backward(retain_graph=True, create_graph=True)
    check.that(v2.grad is not None and v2.grad.requires_grad is True, "accumulated v2.grad must require grad")
    (dv2_du,) = nb.grad(v2.grad.sum(), u2)

    u2t = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    v2t = u2t * u2t
    v2t.retain_grad()
    loss2t = (v2t ** 2).sum()
    loss2t.backward(retain_graph=True, create_graph=True)
    loss2t.backward(retain_graph=True, create_graph=True)
    (dv2_dut,) = torch.autograd.grad(v2t.grad.sum(), u2t)
    _assert_close_torch(v2.grad, v2t.grad, "accumulated v2.grad after 2nd create_graph=True pass")
    _assert_close_torch(dv2_du, dv2_dut, "d(accumulated v2.grad)/du after 2nd create_graph=True pass")


@case("multi-output unbind slots and diamond fan-out run hook once on merged gradient")
def multi_output_and_diamond_fan_out(ctx):
    nb = ctx.solution

    # Diamond fan-out: y feeds two branches; hook on y must fire ONCE with the summed gradient.
    x = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    y = x * 2.0
    calls = []
    y.register_hook(lambda g: (calls.append(g.tolist()), g * 0.5)[1])
    z = (y * 3.0).sum() + (y * y).sum()
    z.backward()
    check.equal(len(calls), 1, label="diamond hook invocation count")

    xt = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, requires_grad=True)
    yt = xt * 2.0
    yt.register_hook(lambda g: g * 0.5)
    zt = (yt * 3.0).sum() + (yt * yt).sum()
    zt.backward()
    _assert_close_torch(x.grad, xt.grad, "diamond fan-out x.grad")

    # Multi-output unbind: independent hooks on row 0 and row 2 leave row 1 unchanged.
    m = nb.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    r0, r1, r2 = m.unbind(dim=0)
    r0.register_hook(lambda g: g * 10.0)
    r2.register_hook(lambda g: g * -2.0)
    (r0.sum() + r1.sum() + r2.sum()).backward()

    mt = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64, requires_grad=True)
    rt0, rt1, rt2 = mt.unbind(dim=0)
    rt0.register_hook(lambda g: g * 10.0)
    rt2.register_hook(lambda g: g * -2.0)
    (rt0.sum() + rt1.sum() + rt2.sum()).backward()
    _assert_close_torch(m.grad, mt.grad, "unbind per-slot hooks")


@case("validation errors for non-grad tensors, non-tensor returns, wrong shape, and wrong dtype")
def validation_errors_matrix(ctx):
    nb = ctx.solution

    # Integer leaf cannot require grad -> register_hook and retain_grad raise RuntimeError.
    i = nb.tensor([1, 2, 3], dtype=dd.int64)
    check.raises(RuntimeError, i.register_hook, lambda g: g, label="register_hook on int64 tensor")
    check.raises(RuntimeError, i.retain_grad, label="retain_grad on int64 tensor")

    # Non-Tensor returns: list and raw dd.Tensor must raise TypeError.
    for bad_val, desc in [([1.0, 2.0], "list"), (dd.tensor([1.0, 2.0], dtype=dd.float64), "dyad.Tensor")]:
        x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        x.register_hook(lambda g, v=bad_val: v)
        check.raises(TypeError, lambda t=x: t.sum().backward(), label=f"hook returning {desc}")

    # Wrong shape on 2D tensor (transposed shape (3, 2) instead of (2, 3)).
    m = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    m.register_hook(lambda g: g.transpose(0, 1))
    check.raises(RuntimeError, lambda: m.sum().backward(), label="hook returning transposed shape")

    # Wrong dtype (float64 expected, float32 returned; float32 expected, float64 returned).
    f64 = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=True)
    f64.register_hook(lambda g: nb.tensor(g.data.to(dd.float32)))
    check.raises(RuntimeError, lambda: f64.sum().backward(), label="hook returning float32 for float64")

    f32 = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float32, requires_grad=True)
    f32.register_hook(lambda g: nb.tensor(g.data.to(dd.float64)))
    check.raises(RuntimeError, lambda: f32.sum().backward(), label="hook returning float64 for float32")


@case("seeded random DAG with mixed hooks and retain_grad matches PyTorch 2.15")
def random_dag_hooks_vs_torch(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)

    for trial in range(5):
        x_vals = [[rng.uniform(-2.0, 2.0) for _ in range(3)] for _ in range(2)]
        w_vals = [[rng.uniform(-1.5, 1.5) for _ in range(3)] for _ in range(2)]
        s1 = rng.uniform(0.5, 2.5)
        b1 = rng.uniform(-1.0, 1.0)
        s2 = rng.uniform(-2.0, 2.0)

        x = nb.tensor(x_vals, dtype=dd.float64, requires_grad=True)
        w = nb.tensor(w_vals, dtype=dd.float64, requires_grad=True)
        h1 = (x * w).tanh()
        h2 = h1 * h1 + x
        h1.retain_grad()
        h1.register_hook(lambda g, sc=s1, sh=b1: g * sc + sh)
        h2.register_hook(lambda g, sc=s2: g * sc)
        h2.retain_grad()
        (h2 * w).sum().backward()

        xt = torch.tensor(x_vals, dtype=torch.float64, requires_grad=True)
        wt = torch.tensor(w_vals, dtype=torch.float64, requires_grad=True)
        h1t = (xt * wt).tanh()
        h2t = h1t * h1t + xt
        h1t.retain_grad()
        h1t.register_hook(lambda g, sc=s1, sh=b1: g * sc + sh)
        h2t.register_hook(lambda g, sc=s2: g * sc)
        h2t.retain_grad()
        (h2t * wt).sum().backward()

        _assert_close_torch(h1.grad, h1t.grad, f"trial {trial} h1.grad")
        _assert_close_torch(h2.grad, h2t.grad, f"trial {trial} h2.grad")
        _assert_close_torch(x.grad, xt.grad, f"trial {trial} x.grad")
        _assert_close_torch(w.grad, wt.grad, f"trial {trial} w.grad")
