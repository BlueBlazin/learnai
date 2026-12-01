"""Tests for nabla-grad-function, a lesson of the chain `nabla`."""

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


@case("faded example: leaf and non-leaf inputs, 1-tuple return, and .grad untouched", public=True)
def faded_example_leaf_and_nonleaf(ctx):
    nb = ctx.solution

    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    w = nb.tensor([5.0, 6.0], dtype=dd.float64, requires_grad=True)
    y = x * 2.0
    z = (y ** 2 + w * 3.0).sum()

    xt = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    wt = torch.tensor([5.0, 6.0], dtype=torch.float64, requires_grad=True)
    yt = xt * 2.0
    zt = (yt ** 2 + wt * 3.0).sum()

    # Single non-leaf input must return a 1-tuple and leave .grad untouched.
    res_single = nb.grad(z, y, retain_graph=True)
    check.that(
        isinstance(res_single, tuple) and len(res_single) == 1,
        f"grad(z, y) must return a 1-tuple for a single Tensor input, got {type(res_single).__name__}",
    )
    (gyt,) = torch.autograd.grad(zt, yt, retain_graph=True)
    _assert_grad_close(res_single[0], gyt, "grad(z, y)")
    check.that(x.grad is None and w.grad is None, "grad(z, y) must not populate leaf .grad")

    # Mixed leaf + non-leaf targets.
    gx, gy = nb.grad(z, (x, y), retain_graph=True)
    gxt, gy2t = torch.autograd.grad(zt, (xt, yt), retain_graph=True)
    _assert_grad_close(gx, gxt, "grad(z, (x, y))[0]")
    _assert_grad_close(gy, gy2t, "grad(z, (x, y))[1]")
    check.that(x.grad is None and w.grad is None, "grad(z, (x, y)) must not populate leaf .grad")


@case("subgraph pruning skips unused sibling branches and nodes upstream of non-leaf targets", public=True)
def subgraph_pruning_skips_unused(ctx):
    nb = ctx.solution
    calls = {"used": 0, "unused": 0, "upstream": 0}

    class Spy(nb.Function):
        @staticmethod
        def forward(fctx, t, tag):
            fctx.tag = tag
            return nb.Tensor(t.data.clone())

        @staticmethod
        def backward(fctx, g):
            calls[fctx.tag] += 1
            return g, None

    # 1. Sibling branch pruning: grad(out, a) must never run Spy("unused").
    a = nb.tensor([1.0, 2.0, 3.0], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([4.0, 5.0, 6.0], dtype=dd.float64, requires_grad=True)
    out = (Spy.apply(a, "used") * 2.0 + Spy.apply(b, "unused") * 5.0).sum()
    (ga,) = nb.grad(out, a)
    _assert_grad_close(ga, torch.tensor([2.0, 2.0, 2.0], dtype=torch.float64), "pruned grad(out, a)")
    check.equal(calls["used"], 1, label="used branch Spy.backward call count")
    check.equal(
        calls["unused"],
        0,
        label="unused branch Spy.backward call count (must be 0 via _needed_nodes pruning)",
    )

    # 2. Upstream of non-leaf target: grad(out2, mid) must never run Spy("upstream").
    c = nb.tensor([2.0, -1.0], dtype=dd.float64, requires_grad=True)
    mid = Spy.apply(c, "upstream") * 3.0
    out2 = (mid * 4.0 + 1.0).sum()
    (g_mid,) = nb.grad(out2, mid)
    _assert_grad_close(g_mid, torch.tensor([4.0, 4.0], dtype=torch.float64), "grad(out2, mid)")
    check.equal(
        calls["upstream"],
        0,
        label="upstream node before non-leaf target must not execute apply",
    )

    # 2b. Unexecuted non-leaf target must NOT have its saved variables released when retain_graph=False.
    x_u = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y_u = x_u * x_u
    z_u = (y_u * 3.0).sum()
    (gy_u,) = nb.grad(z_u, y_u, retain_graph=False)
    _assert_grad_close(gy_u, torch.tensor([3.0, 3.0], dtype=torch.float64), "grad(z_u, y_u)")
    check.that(
        y_u.grad_fn._freed is False,
        "unexecuted target node y_u.grad_fn must not be freed by grad(z_u, y_u, retain_graph=False)",
    )
    check.equal(
        len(y_u.grad_fn.saved_tensors),
        2,
        label="unexecuted target node saved_tensors must remain accessible",
    )

    # 3. Direct check on _needed_nodes.
    p = nb.tensor([1.0], dtype=dd.float64, requires_grad=True)
    q = nb.tensor([2.0], dtype=dd.float64, requires_grad=True)
    p_mid = p * 2.0
    q_mid = q * 3.0
    root_t = p_mid + q_mid
    needed = nb._needed_nodes([root_t.grad_fn], {p._grad_accumulator})
    check.that(
        root_t.grad_fn in needed and p_mid.grad_fn in needed and p._grad_accumulator in needed,
        "_needed_nodes must include all nodes on paths from roots to targets",
    )
    check.that(
        q_mid.grad_fn not in needed and q._grad_accumulator not in needed,
        "_needed_nodes must exclude nodes that cannot reach any target",
    )


@case("multiple outputs, grad_outputs for non-scalars, overlapping outputs, and validation errors", public=True)
def multi_output_and_grad_outputs(ctx):
    nb = ctx.solution
    x_v = [[1.5, -2.0, 0.5], [2.0, 1.0, -1.5]]
    w_v = [[0.5, 1.5, -1.0], [-0.5, 2.0, 0.25]]
    g1_v = [[2.0, -1.0, 0.5], [1.5, 0.25, -3.0]]
    g2_v = [[3.0], [-2.0]]

    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_v, dtype=dd.float64, requires_grad=True)
    y1 = x * w + 1.0  # shape (2, 3)
    y2 = (x + w).sum(dim=-1, keepdim=True)  # shape (2, 1)
    g1 = nb.tensor(g1_v, dtype=dd.float64)
    g2 = nb.tensor(g2_v, dtype=dd.float64)

    gx, gw = nb.grad((y1, y2), (x, w), grad_outputs=(g1, g2), retain_graph=True)

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_v, dtype=torch.float64, requires_grad=True)
    y1t = xt * wt + 1.0
    y2t = (xt + wt).sum(dim=-1, keepdim=True)
    g1t = torch.tensor(g1_v, dtype=torch.float64)
    g2t = torch.tensor(g2_v, dtype=torch.float64)
    gxt, gwt = torch.autograd.grad((y1t, y2t), (xt, wt), grad_outputs=(g1t, g2t), retain_graph=True)
    _assert_grad_close(gx, gxt, "multi-output grad_outputs gx")
    _assert_grad_close(gw, gwt, "multi-output grad_outputs gw")

    # None entry inside grad_outputs allowed for scalar output.
    y_scalar = (x * x).sum()
    y_scalar_t = (xt * xt).sum()
    (gx_mix,) = nb.grad((y_scalar, y1), x, grad_outputs=(None, g1), retain_graph=True)
    (gxt_mix,) = torch.autograd.grad((y_scalar_t, y1t), xt, grad_outputs=(None, g1t), retain_graph=True)
    _assert_grad_close(gx_mix, gxt_mix, "grad_outputs=(None, g1) with scalar + tensor outputs")

    # Overlapping outputs where one output feeds another: y = x * 2; z = y * 3.
    a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    b = a * 2.0
    c = b * 3.0
    gb = nb.tensor([1.0, 2.0], dtype=dd.float64)
    gc = nb.tensor([3.0, 4.0], dtype=dd.float64)
    (ga,) = nb.grad((b, c), a, grad_outputs=(gb, gc))
    at = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    bt = at * 2.0
    ct = bt * 3.0
    (gat,) = torch.autograd.grad(
        (bt, ct),
        at,
        grad_outputs=(
            torch.tensor([1.0, 2.0], dtype=torch.float64),
            torch.tensor([3.0, 4.0], dtype=torch.float64),
        ),
    )
    _assert_grad_close(ga, gat, "overlapping outputs grad((y, z), x)")

    # Error checks for grad_outputs.
    check.raises(RuntimeError, nb.grad, y1, x, label="non-scalar output without grad_outputs")
    check.raises(
        RuntimeError,
        lambda: nb.grad((y1, y2), x, grad_outputs=(None, g2)),
        label="None grad_output for non-scalar y1 must raise RuntimeError",
    )
    check.raises(
        RuntimeError,
        lambda: nb.grad((y1, y2), x, grad_outputs=(g1,)),
        label="mismatched grad_outputs count",
    )
    check.raises(
        RuntimeError,
        lambda: nb.grad(y1, x, grad_outputs=g2),
        label="mismatched grad_output shape",
    )


@case("allow_unused=False raises RuntimeError vs allow_unused=True returns None; non-grad input/output errors", public=True)
def allow_unused_and_validation_errors(ctx):
    nb = ctx.solution
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    unused_leaf = nb.tensor([5.0, 6.0], dtype=dd.float64, requires_grad=True)
    other = nb.tensor([7.0, 8.0], dtype=dd.float64, requires_grad=True)
    unused_nonleaf = other * 2.0
    no_grad_t = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=False)
    z = (x * x).sum()

    # Unused leaf with allow_unused=False raises RuntimeError mentioning allow_unused.
    try:
        nb.grad(z, (x, unused_leaf), retain_graph=True, allow_unused=False)
        check.that(False, "unused leaf with allow_unused=False must raise RuntimeError")
    except RuntimeError as exc:
        check.that(
            "allow_unused" in str(exc) or "unused" in str(exc).lower() or "used" in str(exc).lower(),
            f"unused input error should explain unused tensor, got: {exc}",
        )

    # Unused leaf and non-leaf with allow_unused=True return None at their slots.
    gx, gu_leaf, gu_nonleaf = nb.grad(
        z, (x, unused_leaf, unused_nonleaf), retain_graph=True, allow_unused=True
    )
    _assert_grad_close(gx, torch.tensor([4.0, 6.0], dtype=torch.float64), "used x with allow_unused=True")
    check.that(gu_leaf is None, "unused leaf must map to None when allow_unused=True")
    check.that(gu_nonleaf is None, "unused non-leaf must map to None when allow_unused=True")

    # Non-requires_grad output or input must raise RuntimeError.
    check.raises(RuntimeError, nb.grad, no_grad_t.sum(), x, label="output without requires_grad")
    check.raises(RuntimeError, nb.grad, z, no_grad_t, label="input without requires_grad")


@case("retain_graph defaults to create_graph: frees graph when False, keeps when True or create_graph=True")
def retain_graph_lifetime_semantics(ctx):
    nb = ctx.solution
    x = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y = (x * x).sum()

    # Default retain_graph=None with create_graph=False frees saved tensors after first call.
    (g1,) = nb.grad(y, x)
    _assert_grad_close(g1, torch.tensor([4.0, -6.0], dtype=torch.float64), "first grad call")
    check.raises(RuntimeError, nb.grad, y, x, label="second grad call without retain_graph must fail")

    # With retain_graph=True, repeated grad calls succeed until retain_graph=False.
    x2 = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y2 = (x2 * x2).sum()
    (ga,) = nb.grad(y2, x2, retain_graph=True)
    (gb,) = nb.grad(y2, x2, retain_graph=False)
    _assert_grad_close(ga, torch.tensor([4.0, -6.0], dtype=torch.float64), "retain_graph=True call 1")
    _assert_grad_close(gb, torch.tensor([4.0, -6.0], dtype=torch.float64), "retain_graph=False call 2")
    check.raises(RuntimeError, nb.grad, y2, x2, label="call 3 after retain_graph=False must fail")

    # With create_graph=True and retain_graph=None, retain_graph defaults to True.
    x3 = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
    y3 = (x3 ** 3).sum()
    (gc1,) = nb.grad(y3, x3, create_graph=True)
    check.that(gc1.requires_grad is True, "create_graph=True must return differentiable grad")
    (gc2,) = nb.grad(y3, x3)  # must succeed because previous call defaulted retain_graph=True!
    _assert_grad_close(gc2, torch.tensor([12.0, 27.0], dtype=torch.float64), "second call after create_graph=True")


@case("multi-output node (split), duplicate inputs, and identity grad(y, y) match PyTorch 2.15")
def split_duplicate_and_identity(ctx):
    nb = ctx.solution
    x_v = [1.0, 2.0, 3.0, 4.0]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    p0, p1 = x.split(2)
    loss = (p0 * 2.0).sum() + (p1 * 5.0).sum()

    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    p0t, p1t = xt.split(2)
    losst = (p0t * 2.0).sum() + (p1t * 5.0).sum()

    (gp0,) = nb.grad(loss, p0, retain_graph=True)
    (gp0t,) = torch.autograd.grad(losst, p0t, retain_graph=True)
    _assert_grad_close(gp0, gp0t, "grad wrt split output 0")

    gp0_b, gp1_b = nb.grad(loss, (p0, p1), retain_graph=True)
    gp0t_b, gp1t_b = torch.autograd.grad(losst, (p0t, p1t), retain_graph=True)
    _assert_grad_close(gp0_b, gp0t_b, "grad wrt (p0, p1)[0]")
    _assert_grad_close(gp1_b, gp1t_b, "grad wrt (p0, p1)[1]")

    # Duplicate inputs return the same gradient at both tuple positions.
    gx1, gx2 = nb.grad(loss, (x, x))
    gxt1, gxt2 = torch.autograd.grad(losst, (xt, xt))
    _assert_grad_close(gx1, gxt1, "duplicate input slot 0")
    _assert_grad_close(gx2, gxt2, "duplicate input slot 1")

    # Identity grad(y, y, grad_outputs=g) and grad(scalar_leaf, scalar_leaf).
    u = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    v = u * 4.0
    gv_seed = nb.tensor([7.0, -3.0], dtype=dd.float64)
    (gv,) = nb.grad(v, v, grad_outputs=gv_seed)
    _assert_grad_close(gv, torch.tensor([7.0, -3.0], dtype=torch.float64), "grad(v, v, grad_outputs)")

    s = nb.tensor(3.0, dtype=dd.float64, requires_grad=True)
    (gs,) = nb.grad(s, s)
    _assert_grad_close(gs, torch.tensor(1.0, dtype=torch.float64), "grad(scalar_leaf, scalar_leaf)")


@case("grad leaves pre-existing leaf .grad values completely untouched")
def existing_leaf_grad_untouched(ctx):
    nb = ctx.solution
    x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
    (x * 10.0).sum().backward()  # sets x.grad = [10.0, 10.0]

    (g_new,) = nb.grad((x * x).sum(), x)
    _assert_grad_close(g_new, torch.tensor([4.0, 6.0], dtype=torch.float64), "functional grad result")
    _assert_grad_close(
        x.grad,
        torch.tensor([10.0, 10.0], dtype=torch.float64),
        "pre-existing x.grad must remain unchanged after nb.grad",
    )


@case("deep 2,000-node chain with unused 2,000-node branch prunes iteratively without RecursionError")
def deep_chain_iterative_pruning(ctx):
    nb = ctx.solution
    calls = {"unused": 0}

    class UnusedSpy(nb.Function):
        @staticmethod
        def forward(fctx, t):
            return nb.Tensor(t.data.clone())

        @staticmethod
        def backward(fctx, g):
            calls["unused"] += 1
            return g

    a = nb.tensor(1.0, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
    cur_a = a
    cur_b = UnusedSpy.apply(b)
    for _ in range(2000):
        cur_a = cur_a + 1.0
        cur_b = cur_b + 1.0
    out = cur_a + cur_b
    (ga,) = nb.grad(out, a)
    _assert_grad_close(ga, torch.tensor(1.0, dtype=torch.float64), "2000-node chain grad")
    check.equal(calls["unused"], 0, label="unused 2000-node side branch must not run")


@case("seeded random multi-input, multi-output graphs match torch.autograd.grad in float64")
def seeded_random_grad_vs_torch(ctx):
    nb = ctx.solution
    x_np = ctx.rng.normal(size=(2, 3)).astype(np.float64)
    w_np = ctx.rng.normal(size=(3, 4)).astype(np.float64)
    b_np = ctx.rng.normal(size=(1, 4)).astype(np.float64)
    go1_np = ctx.rng.normal(size=(2, 4)).astype(np.float64)
    go2_np = ctx.rng.normal(size=(2, 3)).astype(np.float64)

    x = nb.tensor(x_np.tolist(), dtype=dd.float64, requires_grad=True)
    w = nb.tensor(w_np.tolist(), dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_np.tolist(), dtype=dd.float64, requires_grad=True)
    h = (x @ w + b).tanh()
    y1 = h * 1.5
    y2 = x * x + 0.5

    xt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    ht = (xt @ wt + bt).tanh()
    y1t = ht * 1.5
    y2t = xt * xt + 0.5

    go1 = nb.tensor(go1_np.tolist(), dtype=dd.float64)
    go2 = nb.tensor(go2_np.tolist(), dtype=dd.float64)
    go1t = torch.tensor(go1_np, dtype=torch.float64)
    go2t = torch.tensor(go2_np, dtype=torch.float64)

    gx, gw, gb, gh = nb.grad((y1, y2), (x, w, b, h), grad_outputs=(go1, go2))
    gxt, gwt, gbt, ght = torch.autograd.grad((y1t, y2t), (xt, wt, bt, ht), grad_outputs=(go1t, go2t))

    _assert_grad_close(gx, gxt, "random grad gx")
    _assert_grad_close(gw, gwt, "random grad gw")
    _assert_grad_close(gb, gbt, "random grad gb")
    _assert_grad_close(gh, ght, "random grad gh")
    check.that(
        x.grad is None and w.grad is None and b.grad is None,
        "random multi-input grad must leave all .grad attributes None",
    )
