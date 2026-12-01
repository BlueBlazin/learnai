"""Tests for nabla-cat-stack-split, a lesson of the chain `nabla`."""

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
    check.allclose(got_arr, exp_arr, rtol=rtol, atol=atol, label=label)


def _rand_nested(rng, shape, lo=-1.5, hi=1.5):
    if not shape:
        return round(rng.uniform(lo, hi), 4)
    return [_rand_nested(rng, shape[1:], lo, hi) for _ in range(shape[0])]


@case("worked verification: cat, stack, and multi-output split/unbind with unused slots match PyTorch", public=True)
def worked_example(ctx):
    nb = ctx.solution

    # 1. cat unequal sizes along dim=1 (catches cat_assumes_equal_sizes, cat_hardcodes_dim_zero).
    a_v = [[1.0, 2.0], [3.0, 4.0]]
    b_v = [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]]
    gc_v = [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]
    a = nb.tensor(a_v, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_v, dtype=dd.float64, requires_grad=True)
    at = torch.tensor(a_v, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_v, dtype=torch.float64, requires_grad=True)
    c = nb.cat([a, b], dim=1)
    ct = torch.cat([at, bt], dim=1)
    check.that(isinstance(c.grad_fn, nb.CatBackward), "cat must attach CatBackward")
    _assert_tensor_close(c, ct, "worked cat forward")
    c.backward(nb.tensor(gc_v, dtype=dd.float64))
    ct.backward(torch.tensor(gc_v, dtype=torch.float64))
    _assert_grad_close(a.grad, at.grad, "worked cat a.grad")
    _assert_grad_close(b.grad, bt.grad, "worked cat b.grad")

    # 2. stack along dim=1 (catches stack_uses_split_instead_of_unbind).
    s1_v, s2_v = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    gs_v = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    s1 = nb.tensor(s1_v, dtype=dd.float64, requires_grad=True)
    s2 = nb.tensor(s2_v, dtype=dd.float64, requires_grad=True)
    s1t = torch.tensor(s1_v, dtype=torch.float64, requires_grad=True)
    s2t = torch.tensor(s2_v, dtype=torch.float64, requires_grad=True)
    st = nb.stack([s1, s2], dim=1)
    stt = torch.stack([s1t, s2t], dim=1)
    check.that(isinstance(st.grad_fn, nb.StackBackward), "stack must attach StackBackward")
    _assert_tensor_close(st, stt, "worked stack forward")
    st.backward(nb.tensor(gs_v, dtype=dd.float64))
    stt.backward(torch.tensor(gs_v, dtype=torch.float64))
    _assert_grad_close(s1.grad, s1t.grad, "worked stack s1.grad")
    _assert_grad_close(s2.grad, s2t.grad, "worked stack s2.grad")

    # 3. split([2, 1, 2], dim=1): shared single SplitBackward node, distinct output_nr, unused p1, fan-out on p0.
    # Catches split_separate_nodes_per_output, split_crashes_on_none_slot, split_hardcodes_dim_zero.
    x_v = [[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]]
    x = nb.tensor(x_v, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(x_v, dtype=torch.float64, requires_grad=True)
    p0, p1, p2 = x.split([2, 1, 2], dim=1)
    check.that(
        isinstance(p0.grad_fn, nb.SplitBackward) and p0.grad_fn is p1.grad_fn is p2.grad_fn,
        "all pieces returned by split must share one SplitBackward node",
    )
    check.equal((p0.output_nr, p1.output_nr, p2.output_nr), (0, 1, 2), label="split output_nr")
    check.equal(p0.grad_fn.num_inputs, 3, label="SplitBackward.num_inputs")
    loss = (p0 * 2.0).sum() + (p0 * 3.0).sum() + (p2 * 7.0).sum()
    loss.backward()
    q0, _q1, q2 = xt.split([2, 1, 2], dim=1)
    ((q0 * 2.0).sum() + (q0 * 3.0).sum() + (q2 * 7.0).sum()).backward()
    _assert_grad_close(x.grad, xt.grad, "worked split x.grad")

    # 4. unbind(dim=0): shared single UnbindBackward node, distinct output_nr, unused r1 (catches unbind_crashes_on_none_slot).
    u_v = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    u = nb.tensor(u_v, dtype=dd.float64, requires_grad=True)
    ut = torch.tensor(u_v, dtype=torch.float64, requires_grad=True)
    r0, r1, r2 = u.unbind(dim=0)
    check.that(
        isinstance(r0.grad_fn, nb.UnbindBackward) and r0.grad_fn is r1.grad_fn is r2.grad_fn,
        "all slices returned by unbind must share one UnbindBackward node",
    )
    check.equal((r0.output_nr, r1.output_nr, r2.output_nr), (0, 1, 2), label="unbind output_nr")
    check.equal(r0.grad_fn.num_inputs, 3, label="UnbindBackward.num_inputs")
    ((r0 * 1.5).sum() + (r2 * -2.0).sum()).backward()
    t0, _t1, t2 = ut.unbind(dim=0)
    ((t0 * 1.5).sum() + (t2 * -2.0).sum()).backward()
    _assert_grad_close(u.grad, ut.grad, "worked unbind u.grad")


@case("cat and stack across dims (0, 1, 2, negative) and mixed requires_grad inputs", public=True)
def cat_and_stack_dims_and_mixed_grad(ctx):
    nb = ctx.solution
    rng = random.Random(120)

    # 1. cat with 3 unequal tensors along dim=0, dim=1, dim=2, and dim=-1.
    for dim, shapes in [
        (0, [(1, 3, 4), (2, 3, 4), (3, 3, 4)]),
        (1, [(2, 1, 4), (2, 3, 4), (2, 2, 4)]),
        (2, [(2, 3, 2), (2, 3, 1), (2, 3, 4)]),
        (-1, [(2, 3, 3), (2, 3, 2)]),
    ]:
        raws = [_rand_nested(rng, sh) for sh in shapes]
        ts = [nb.tensor(r, dtype=dd.float64, requires_grad=True) for r in raws]
        pts = [torch.tensor(r, dtype=torch.float64, requires_grad=True) for r in raws]
        out = nb.cat(ts, dim=dim)
        out_t = torch.cat(pts, dim=dim)
        _assert_tensor_close(out, out_t, f"cat(dim={dim}) forward")
        seed = _rand_nested(rng, out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        for i, (t, pt) in enumerate(zip(ts, pts)):
            _assert_grad_close(t.grad, pt.grad, f"cat(dim={dim}) input {i} grad")

    # 2. Mixed requires_grad in cat: non-grad first, grad second, non-grad third!
    # Catches cat_requires_all_grad and cat_drops_nograd_edges.
    r0 = _rand_nested(rng, (2, 2))
    r1 = _rand_nested(rng, (2, 3))
    r2 = _rand_nested(rng, (2, 1))
    seed_m = _rand_nested(rng, (2, 6))
    t0 = nb.tensor(r0, dtype=dd.float64, requires_grad=False)
    t1 = nb.tensor(r1, dtype=dd.float64, requires_grad=True)
    t2 = nb.tensor(r2, dtype=dd.float64, requires_grad=False)
    pt0 = torch.tensor(r0, dtype=torch.float64, requires_grad=False)
    pt1 = torch.tensor(r1, dtype=torch.float64, requires_grad=True)
    pt2 = torch.tensor(r2, dtype=torch.float64, requires_grad=False)
    cm = nb.cat([t0, t1, t2], dim=1)
    cmt = torch.cat([pt0, pt1, pt2], dim=1)
    check.that(cm.requires_grad and isinstance(cm.grad_fn, nb.CatBackward), "cat with mixed requires_grad must attach CatBackward")
    cm.backward(nb.tensor(seed_m, dtype=dd.float64))
    cmt.backward(torch.tensor(seed_m, dtype=torch.float64))
    check.that(t0.grad is None and t2.grad is None, "non-grad inputs to cat must keep .grad=None")
    _assert_grad_close(t1.grad, pt1.grad, "cat mixed requires_grad middle tensor grad")

    # 3. stack along dim=0, dim=1, and dim=-1 with mixed requires_grad.
    for dim in (0, 1, -1):
        a_r = _rand_nested(rng, (2, 3))
        b_r = _rand_nested(rng, (2, 3))
        a = nb.tensor(a_r, dtype=dd.float64, requires_grad=False)
        b = nb.tensor(b_r, dtype=dd.float64, requires_grad=True)
        at = torch.tensor(a_r, dtype=torch.float64, requires_grad=False)
        bt = torch.tensor(b_r, dtype=torch.float64, requires_grad=True)
        out = nb.stack([a, b], dim=dim)
        out_t = torch.stack([at, bt], dim=dim)
        _assert_tensor_close(out, out_t, f"stack(dim={dim}) forward")
        seed = _rand_nested(rng, out.shape)
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        check.that(a.grad is None, f"stack(dim={dim}) non-grad input must keep .grad=None")
        _assert_grad_close(b.grad, bt.grad, f"stack(dim={dim}) grad input b.grad")

    # 4. Generator iterables must work for both cat and stack (forward and backward).
    ga_r = _rand_nested(rng, (2, 2))
    gb_r = _rand_nested(rng, (2, 3))
    ga = nb.tensor(ga_r, dtype=dd.float64, requires_grad=True)
    gb = nb.tensor(gb_r, dtype=dd.float64, requires_grad=True)
    gat = torch.tensor(ga_r, dtype=torch.float64, requires_grad=True)
    gbt = torch.tensor(gb_r, dtype=torch.float64, requires_grad=True)
    c_gen = nb.cat((t for t in [ga, gb]), dim=1)
    c_gent = torch.cat([gat, gbt], dim=1)
    _assert_tensor_close(c_gen, c_gent, "cat(generator) forward")
    seed_cg = _rand_nested(rng, (2, 5))
    c_gen.backward(nb.tensor(seed_cg, dtype=dd.float64))
    c_gent.backward(torch.tensor(seed_cg, dtype=torch.float64))
    _assert_grad_close(ga.grad, gat.grad, "cat(generator) ga.grad")
    _assert_grad_close(gb.grad, gbt.grad, "cat(generator) gb.grad")

    sa_r = _rand_nested(rng, (2, 3))
    sb_r = _rand_nested(rng, (2, 3))
    sa = nb.tensor(sa_r, dtype=dd.float64, requires_grad=True)
    sb = nb.tensor(sb_r, dtype=dd.float64, requires_grad=True)
    sat = torch.tensor(sa_r, dtype=torch.float64, requires_grad=True)
    sbt = torch.tensor(sb_r, dtype=torch.float64, requires_grad=True)
    s_gen = nb.stack((t for t in [sa, sb]), dim=1)
    s_gent = torch.stack([sat, sbt], dim=1)
    _assert_tensor_close(s_gen, s_gent, "stack(generator) forward")
    seed_sg = _rand_nested(rng, (2, 2, 3))
    s_gen.backward(nb.tensor(seed_sg, dtype=dd.float64))
    s_gent.backward(torch.tensor(seed_sg, dtype=torch.float64))
    _assert_grad_close(sa.grad, sat.grad, "stack(generator) sa.grad")
    _assert_grad_close(sb.grad, sbt.grad, "stack(generator) sb.grad")


@case("split (int with remainder and size list), unbind (dim 0/1/-1), chunk, and direct p1.backward", public=True)
def split_unbind_chunk_and_direct_backward(ctx):
    nb = ctx.solution
    rng = random.Random(240)
    raw = _rand_nested(rng, (2, 5, 3))

    # 1. Integer split_size with uneven remainder (5 -> [2, 2, 1]) along dim=1 and dim=-2.
    x = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    p0, p1, p2 = x.split(2, dim=-2)
    q0, _q1, q2 = xt.split(2, dim=-2)
    check.that(p0.grad_fn is p1.grad_fn is p2.grad_fn, "split(int) must share one SplitBackward node")
    check.equal((p0.output_nr, p1.output_nr, p2.output_nr), (0, 1, 2), label="split(int) output_nr")
    check.equal(p0.grad_fn.num_inputs, 3, label="split(int) num_inputs")
    # Use only p0 (twice, fan-out) and p2 (uneven remainder), leaving p1 unused.
    ((p0 * p0).sum() + (p2 * -1.5).sum()).backward()
    ((q0 * q0).sum() + (q2 * -1.5).sum()).backward()
    _assert_grad_close(x.grad, xt.grad, "split(int) partial + fan-out x.grad")

    # 2. Direct backward() on a non-zero output_nr piece (p1.backward(...)).
    xd = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xdt = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    _dp0, dp1, _dp2 = xd.split([1, 2, 2], dim=1)
    _dq0, dq1, _dq2 = xdt.split([1, 2, 2], dim=1)
    seed_p1 = _rand_nested(rng, dp1.shape)
    dp1.backward(nb.tensor(seed_p1, dtype=dd.float64))
    dq1.backward(torch.tensor(seed_p1, dtype=torch.float64))
    _assert_grad_close(xd.grad, xdt.grad, "direct p1.backward (output_nr=1) x.grad")

    # 3. unbind along dim=0, dim=1, and dim=-1 with partial use and direct backward on non-zero output_nr.
    for dim in (0, 1, -1):
        u = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
        ut = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
        pieces = u.unbind(dim=dim)
        pieces_t = ut.unbind(dim=dim)
        check.that(
            all(p.grad_fn is pieces[0].grad_fn for p in pieces),
            f"unbind(dim={dim}) must share one UnbindBackward node",
        )
        check.equal(
            tuple(p.output_nr for p in pieces),
            tuple(range(len(pieces))),
            label=f"unbind(dim={dim}) output_nr",
        )
        check.equal(pieces[0].grad_fn.num_inputs, len(pieces), label=f"unbind(dim={dim}) num_inputs")
        # Call direct backward on the last slice (non-zero output_nr).
        seed_last = _rand_nested(rng, pieces[-1].shape)
        pieces[-1].backward(nb.tensor(seed_last, dtype=dd.float64))
        pieces_t[-1].backward(torch.tensor(seed_last, dtype=torch.float64))
        _assert_grad_close(u.grad, ut.grad, f"unbind(dim={dim}) direct last-piece backward")

    # 4. Given chunk(3, dim=1) with uneven chunks (5 -> [2, 2, 1]).
    xc = nb.tensor(raw, dtype=dd.float64, requires_grad=True)
    xct = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    c0, c1, c2 = xc.chunk(3, dim=1)
    ct0, _ct1, ct2 = xct.chunk(3, dim=1)
    check.that(c0.grad_fn is c1.grad_fn is c2.grad_fn, "chunk pieces must share one SplitBackward node")
    ((c0 * 2.0).sum() + (c2 * -3.0).sum()).backward()
    ((ct0 * 2.0).sum() + (ct2 * -3.0).sum()).backward()
    _assert_grad_close(xc.grad, xct.grad, "chunk(3, dim=1) partial backward")


@case("all four backward nodes stay differentiable under _grad_enabled=True", public=True)
def backward_nodes_differentiable(ctx):
    nb = ctx.solution
    a = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=True)
    b = nb.tensor([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]], dtype=dd.float64, requires_grad=True)
    s1 = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
    s2 = nb.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=dd.float64, requires_grad=True)
    x = nb.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]], dtype=dd.float64, requires_grad=True)

    prev = nb._grad_enabled
    nb._grad_enabled = True
    try:
        # 1. CatBackward (catches cat_raw_data_math)
        cat_node = nb.cat([a, b], dim=1).grad_fn
        check.equal(cat_node.saved_tensors, (), label="CatBackward.saved_tensors must be empty")
        gc = nb.ones((2, 5), dtype=dd.float64, requires_grad=True)
        ga, gb = cat_node.apply(gc)
        check.equal(ga.shape, a.shape, label="CatBackward.apply ga shape")
        check.equal(gb.shape, b.shape, label="CatBackward.apply gb shape")
        check.that(
            ga.requires_grad and ga.grad_fn is not None and gb.requires_grad and gb.grad_fn is not None,
            "CatBackward.apply must return differentiable gradients under _grad_enabled=True",
        )
        ((ga * 2.0).sum() + (gb * -3.0).sum()).backward()
        _assert_grad_close(
            gc.grad,
            torch.tensor([[2.0, 2.0, -3.0, -3.0, -3.0], [2.0, 2.0, -3.0, -3.0, -3.0]], dtype=torch.float64),
            "CatBackward double-backward gc.grad",
        )

        # 2. StackBackward (also verifies shape has no stray size-1 axis!)
        stack_node = nb.stack([s1, s2], dim=1).grad_fn
        check.equal(stack_node.saved_tensors, (), label="StackBackward.saved_tensors must be empty")
        gs = nb.ones((2, 2, 3), dtype=dd.float64, requires_grad=True)
        gs1, gs2 = stack_node.apply(gs)
        check.equal(gs1.shape, s1.shape, label="StackBackward.apply gs1 shape")
        check.equal(gs2.shape, s2.shape, label="StackBackward.apply gs2 shape")
        check.that(
            gs1.requires_grad and gs1.grad_fn is not None and gs2.requires_grad and gs2.grad_fn is not None,
            "StackBackward.apply must return differentiable gradients under _grad_enabled=True",
        )
        ((gs1 * 2.0).sum() + (gs2 * -3.0).sum()).backward()
        _assert_grad_close(
            gs.grad,
            torch.tensor(
                [[[2.0, 2.0, 2.0], [-3.0, -3.0, -3.0]], [[2.0, 2.0, 2.0], [-3.0, -3.0, -3.0]]],
                dtype=torch.float64,
            ),
            "StackBackward double-backward gs.grad",
        )

        # 3. SplitBackward with a None slot
        p0, _p1, _p2 = x.split([2, 1, 2], dim=1)
        check.equal(p0.grad_fn.saved_tensors, (), label="SplitBackward.saved_tensors must be empty")
        g_sp0 = nb.ones((2, 2), dtype=dd.float64, requires_grad=True)
        g_sp2 = nb.ones((2, 2), dtype=dd.float64, requires_grad=True)
        (gx,) = p0.grad_fn.apply(g_sp0, None, g_sp2)
        check.equal(gx.shape, x.shape, label="SplitBackward.apply gx shape")
        check.that(
            gx.requires_grad and gx.grad_fn is not None,
            "SplitBackward.apply must return a differentiable Tensor under _grad_enabled=True",
        )
        w_sp = nb.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]], dtype=dd.float64)
        (gx * w_sp).sum().backward()
        _assert_grad_close(g_sp0.grad, torch.tensor([[1.0, 2.0], [6.0, 7.0]], dtype=torch.float64), "SplitBackward 2nd g0")
        _assert_grad_close(g_sp2.grad, torch.tensor([[4.0, 5.0], [9.0, 10.0]], dtype=torch.float64), "SplitBackward 2nd g2")

        # 4. UnbindBackward with a None slot
        r0, _r1 = x.unbind(dim=0)
        check.equal(r0.grad_fn.saved_tensors, (), label="UnbindBackward.saved_tensors must be empty")
        g_u0 = nb.ones((5,), dtype=dd.float64, requires_grad=True)
        (gu,) = r0.grad_fn.apply(g_u0, None)
        check.equal(gu.shape, x.shape, label="UnbindBackward.apply gu shape")
        check.that(
            gu.requires_grad and gu.grad_fn is not None,
            "UnbindBackward.apply must return a differentiable Tensor under _grad_enabled=True",
        )
        (gu * w_sp).sum().backward()
        _assert_grad_close(g_u0.grad, torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float64), "UnbindBackward 2nd g0")
    finally:
        nb._grad_enabled = prev


@case("non-grad inputs and _grad_enabled=False return non-differentiable outputs")
def non_grad_inputs(ctx):
    nb = ctx.solution
    a = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=False)
    b = nb.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=dd.float64, requires_grad=False)

    for name, out in [("cat", nb.cat([a, b], dim=1)), ("stack", nb.stack([a, b], dim=0))]:
        check.that(
            out.requires_grad is False and out.grad_fn is None,
            f"{name} on non-grad inputs must return requires_grad=False and grad_fn=None",
        )
    for name, pieces in [("split", a.split(1, dim=1)), ("unbind", a.unbind(dim=0)), ("chunk", a.chunk(2, dim=1))]:
        check.that(
            all(p.requires_grad is False and p.grad_fn is None for p in pieces),
            f"{name} on a non-grad tensor must return non-differentiable pieces",
        )

    ag = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=True)
    bg = nb.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=dd.float64, requires_grad=True)
    prev = nb._grad_enabled
    nb._grad_enabled = False
    try:
        for name, out in [("cat", nb.cat([ag, bg], dim=1)), ("stack", nb.stack([ag, bg], dim=0))]:
            check.that(
                out.requires_grad is False and out.grad_fn is None,
                f"{name} with _grad_enabled=False must return requires_grad=False and grad_fn=None",
            )
        for name, pieces in [("split", ag.split(1, dim=1)), ("unbind", ag.unbind(dim=0))]:
            check.that(
                all(p.requires_grad is False and p.grad_fn is None for p in pieces),
                f"{name} with _grad_enabled=False must return non-differentiable pieces",
            )
    finally:
        nb._grad_enabled = prev


@case("float32 precision matches PyTorch 2.15 across cat, stack, split, and unbind")
def float32_accuracy(ctx):
    nb = ctx.solution
    rng = random.Random(360)
    a_r = _rand_nested(rng, (2, 3))
    b_r = _rand_nested(rng, (2, 4))
    a = nb.tensor(a_r, dtype=dd.float32, requires_grad=True)
    b = nb.tensor(b_r, dtype=dd.float32, requires_grad=True)
    at = torch.tensor(a_r, dtype=torch.float32, requires_grad=True)
    bt = torch.tensor(b_r, dtype=torch.float32, requires_grad=True)

    c = nb.cat([a, b], dim=1)
    p0, _p1, p2 = c.split([2, 2, 3], dim=1)
    r0, r1 = p2.unbind(dim=0)
    loss = (p0 * 1.5).sum() + (nb.stack([r0, r1], dim=-1) * -0.5).sum()

    ct = torch.cat([at, bt], dim=1)
    q0, _q1, q2 = ct.split([2, 2, 3], dim=1)
    t0, t1 = q2.unbind(dim=0)
    losst = (q0 * 1.5).sum() + (torch.stack([t0, t1], dim=-1) * -0.5).sum()

    _assert_tensor_close(loss, losst, "float32 cat/split/unbind/stack forward", rtol=1e-5, atol=1e-6)
    loss.backward()
    losst.backward()
    _assert_grad_close(a.grad, at.grad, "float32 a.grad", rtol=1e-5, atol=1e-6)
    _assert_grad_close(b.grad, bt.grad, "float32 b.grad", rtol=1e-5, atol=1e-6)


@case("seeded random compositions of cat, stack, split, unbind, and chunk pass PyTorch and gradcheck")
def seeded_random_cat_split_property(ctx):
    nb = ctx.solution
    rng = random.Random(ctx.seed)
    a_r = _rand_nested(rng, (2, 3))
    b_r = _rand_nested(rng, (2, 2))
    a = nb.tensor(a_r, dtype=dd.float64, requires_grad=True)
    b = nb.tensor(b_r, dtype=dd.float64, requires_grad=True)
    at = torch.tensor(a_r, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b_r, dtype=torch.float64, requires_grad=True)

    def fn_n(u, v):
        joined = nb.cat([u, v], dim=1)  # (2, 5)
        p0, _p1, p2 = joined.split([2, 1, 2], dim=1)
        stacked = nb.stack([p0, p2], dim=-1)  # (2, 2, 2)
        u0, u1 = stacked.unbind(dim=0)
        c0, _c1 = u.chunk(2, dim=1)
        return (u0 * 1.3).sum() + (u1 * -0.8).sum() + (c0 * 2.1).sum()

    def fn_t(u, v):
        joined = torch.cat([u, v], dim=1)
        p0, _p1, p2 = joined.split([2, 1, 2], dim=1)
        stacked = torch.stack([p0, p2], dim=-1)
        u0, u1 = stacked.unbind(dim=0)
        c0, _c1 = u.chunk(2, dim=1)
        return (u0 * 1.3).sum() + (u1 * -0.8).sum() + (c0 * 2.1).sum()

    out = fn_n(a, b)
    out_t = fn_t(at, bt)
    _assert_tensor_close(out, out_t, "random composition forward")
    out.backward()
    out_t.backward()
    _assert_grad_close(a.grad, at.grad, "random composition a.grad")
    _assert_grad_close(b.grad, bt.grad, "random composition b.grad")
    check.that(nb.gradcheck(fn_n, (a, b)) is True, "gradcheck failed on random cat/stack/split/unbind/chunk")
