"""Comprehensive differential and finite-difference test suite for nabla.

One test class per lesson of chain ``nabla``, in lesson order. Each class declares
``lesson = "<lesson-id>"`` and uses only what the library defines up to that lesson so
``check_prefix.py`` can verify the prefix property for every cut of the chain.
"""

import math
import random
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
for _sibling in ("dyad", "backprop"):
    _p = _HERE.parent / _sibling
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

import dyad as dd
import nabla as nb
import pytest
import torch
import torch.nn.functional as F
from torch import nn

RTOL = 1e-9
ATOL = 1e-9


def _pair(data, requires_grad=True):
    """Build matching float64 ``(nabla.Tensor, torch.Tensor)``."""
    nt = nb.tensor(data, dtype=dd.float64, requires_grad=requires_grad)
    tt = torch.tensor(data, dtype=torch.float64, requires_grad=requires_grad)
    return nt, tt


def _assert_close(got, expected, rtol=RTOL, atol=ATOL, label=""):
    """Compare a ``nabla.Tensor`` (or ``dd.Tensor``) against a ``torch.Tensor`` or nested list."""
    got_vals = got.tolist() if hasattr(got, "tolist") else got
    exp_vals = expected.tolist() if hasattr(expected, "tolist") else expected
    got_shape = got.shape if hasattr(got, "shape") else None
    exp_shape = tuple(expected.shape) if hasattr(expected, "shape") else None
    if got_shape is not None and exp_shape is not None:
        assert got_shape == exp_shape, f"{label} shape mismatch: {got_shape} vs {exp_shape}"

    def _walk(a, b, path=()):
        if isinstance(a, list):
            assert isinstance(b, list) and len(a) == len(b), f"{label} len mismatch at {path}"
            for idx, (ai, bi) in enumerate(zip(a, b)):
                _walk(ai, bi, (*path, idx))
            return
        if math.isnan(b):
            assert math.isnan(a), f"{label} expected nan at {path}, got {a}"
            return
        assert math.isclose(a, b, rel_tol=rtol, abs_tol=atol), (
            f"{label} mismatch at {path}: got {a!r}, expected {b!r} "
            f"(diff={abs(a - b):.3e})"
        )

    _walk(got_vals, exp_vals)


# =====================================================================================
# Module 3: nabla (orders 10..150)
# =====================================================================================


class TestGraphRecording:
    lesson = "nabla-graph-recording"

    def test_leaf_and_metadata(self):
        x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
        assert x.shape == (2, 3)
        assert x.dtype is dd.float64
        assert x.ndim == 2
        assert x.numel() == 6
        assert x.is_leaf is True
        assert x.grad is None
        assert x.grad_fn is None
        assert x.output_nr == 0
        assert "requires_grad=True" in repr(x)

        with pytest.raises(RuntimeError):
            nb.tensor([1, 2, 3], dtype=dd.int64, requires_grad=True)

    def test_add_mul_graph_structure(self):
        a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        b = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=False)
        c = a + b
        assert c.requires_grad is True
        assert c.is_leaf is False
        assert isinstance(c.grad_fn, nb.AddBackward)
        assert isinstance(c.grad_fn.next_edges[0].function, nb.AccumulateGrad)
        assert c.grad_fn.next_edges[0].function.variable is a
        assert c.grad_fn.next_edges[0].input_nr == 0
        assert c.grad_fn.next_edges[1].function is None
        assert "AddBackward" in repr(c)

        d = c * a
        assert isinstance(d.grad_fn, nb.MulBackward)
        assert d.grad_fn.next_edges[0] == nb.Edge(c.grad_fn, 0)
        # Same AccumulateGrad sink reused when `a` appears again.
        assert d.grad_fn.next_edges[1].function is c.grad_fn.next_edges[0].function
        assert d.grad_fn.sequence_nr > c.grad_fn.sequence_nr
        assert len(d.grad_fn.saved_tensors) == 2

        # No grad inputs -> no grad_fn.
        p = nb.tensor([2.0, 3.0], dtype=dd.float64)
        q = p * 5.0 + 1.0
        assert q.requires_grad is False
        assert q.grad_fn is None
        assert q.is_leaf is True


class TestFirstBackward:
    lesson = "nabla-first-backward"

    def test_chain_and_tree_backward(self):
        a, at = _pair(2.5)
        b, bt = _pair(-1.5)
        c, ct = _pair(4.0)
        y = (a + b) * c
        yt = (at + bt) * ct
        y.backward()
        yt.backward()
        _assert_close(a.grad, at.grad)
        _assert_close(b.grad, bt.grad)
        _assert_close(c.grad, ct.grad)

    def test_scalar_rule_and_explicit_seed(self):
        x, xt = _pair([1.0, 2.0, 3.0])
        y = x * 3.0 + 1.0
        with pytest.raises(RuntimeError):
            y.backward()
        seed = nb.tensor([0.5, -1.0, 2.0], dtype=dd.float64)
        y.backward(seed)
        (xt * 3.0 + 1.0).backward(torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64))
        _assert_close(x.grad, xt.grad)

    def test_leaf_accumulation_across_fresh_graphs(self):
        x, xt = _pair(3.0)
        (x * 2.0).backward()
        (x * 5.0).backward()
        (xt * 2.0).backward()
        (xt * 5.0).backward()
        _assert_close(x.grad, xt.grad)


class TestFanOut:
    lesson = "nabla-fan-out"

    def test_self_mul_and_diamond(self):
        x, xt = _pair(3.5)
        # x * x -> derivative is 2x = 7.0
        y = x * x
        y.backward()
        (xt * xt).backward()
        _assert_close(x.grad, xt.grad)

        # Diamond: a -> u = a * 2, v = a * 3 -> out = u * v + u + v = 6a^2 + 5a
        a, at = _pair(2.0)
        u = a * 2.0
        v = a * 3.0
        out = u * v + u + v
        out.backward()
        ut = at * 2.0
        vt = at * 3.0
        (ut * vt + ut + vt).backward()
        _assert_close(a.grad, at.grad)

    def test_deep_diamond_ordering(self):
        x, xt = _pair([1.2, -0.7, 2.3])
        h = x
        ht = xt
        for k in range(5):
            h = (h + 0.5) * (h + float(k + 1))
            ht = (ht + 0.5) * (ht + float(k + 1))
        seed = nb.tensor([1.0, 1.0, 1.0], dtype=dd.float64)
        h.backward(seed)
        ht.backward(torch.ones(3, dtype=torch.float64))
        _assert_close(x.grad, xt.grad)


class TestGradcheck:
    lesson = "nabla-gradcheck"

    def test_gradcheck_accepts_valid(self):
        x = nb.tensor([[1.2, -0.5], [0.7, 2.1]], dtype=dd.float64, requires_grad=True)
        y = nb.tensor([[0.3, 1.4], [-1.1, 0.8]], dtype=dd.float64, requires_grad=True)
        assert nb.gradcheck(lambda a, b: (a * b + a * a) * (b + 1.5), (x, y))

    def test_gradcheck_rejects_wrong_backward(self):
        class BrokenMulBackward(nb.Node):
            def __init__(self, a, b):
                super().__init__(
                    next_edges=(nb._make_edge(a), nb._make_edge(b)),
                    input_metadata=(
                        nb.InputMetadata(a.shape, a.dtype, a.device),
                        nb.InputMetadata(b.shape, b.dtype, b.device),
                    ),
                )
                self.save_for_backward(a, b)

            def apply(self, grad):
                a, b = self.saved_tensors
                return (grad * b * 2.0, grad * a)  # planted 2x bug

        def broken_mul(a, b):
            out = a.data * b.data
            if a.requires_grad or b.requires_grad:
                return nb.Tensor(out, requires_grad=True, grad_fn=BrokenMulBackward(a, b))
            return nb.Tensor(out, requires_grad=False)

        x = nb.tensor([1.5, -2.0], dtype=dd.float64, requires_grad=True)
        y = nb.tensor([0.7, 1.3], dtype=dd.float64, requires_grad=True)
        assert nb.gradcheck(broken_mul, (x, y), raise_exception=False) is False
        with pytest.raises(AssertionError):
            nb.gradcheck(broken_mul, (x, y), raise_exception=True)


class TestBroadcastArith:
    lesson = "nabla-broadcast-arith"

    def test_sum_to_size(self):
        g = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64)
        _assert_close(nb.sum_to_size(g, (1, 3)), torch.tensor([[5.0, 7.0, 9.0]], dtype=torch.float64))
        _assert_close(nb.sum_to_size(g, (3,)), torch.tensor([5.0, 7.0, 9.0], dtype=torch.float64))
        _assert_close(nb.sum_to_size(g, (2, 1)), torch.tensor([[6.0], [15.0]], dtype=torch.float64))
        _assert_close(nb.sum_to_size(g, ()), torch.tensor(21.0, dtype=torch.float64))
        x = nb.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float64, requires_grad=True)
        assert nb.gradcheck(lambda t: nb.sum_to_size(t, (1, 3)), x)
        assert nb.gradcheck(lambda t: nb.sum_to_size(t, (2, 1)), x)
        assert nb.gradcheck(lambda t: nb.sum_to_size(t, ()), x)

    def test_broadcast_add_sub_mul_div_neg(self):
        a, at = _pair([[1.5, -2.0, 0.7], [3.1, 0.4, -1.2]])
        b, bt = _pair([0.8, -1.3, 2.5])
        c, ct = _pair([[2.2], [-0.9]])

        def fn(x, y, z):
            return -((x + y) * (x - z)) / (y * y + 1.5)

        out = fn(a, b, c)
        out_t = fn(at, bt, ct)
        _assert_close(out, out_t)

        seed_vals = [[0.4, -0.2, 1.1], [-0.5, 0.8, 0.3]]
        out.backward(nb.tensor(seed_vals, dtype=dd.float64))
        out_t.backward(torch.tensor(seed_vals, dtype=torch.float64))
        _assert_close(a.grad, at.grad, label="a.grad")
        _assert_close(b.grad, bt.grad, label="b.grad")
        _assert_close(c.grad, ct.grad, label="c.grad")
        assert nb.gradcheck(fn, (a, b, c))


class TestPowExpLog:
    lesson = "nabla-pow-exp-log"

    def test_pow_sqrt_exp_log_gradcheck_and_torch(self):
        x, xt = _pair([[0.5, 1.4, 2.2], [0.9, 1.8, 3.1]])
        y, yt = _pair([[1.5, -0.5, 2.0], [0.7, 1.2, -1.0]])

        def fn(a, b):
            return (a ** 2.5) + (a ** b) + a.sqrt() + (a * 0.3).exp() + (a + 1.0).log()

        out = fn(x, y)
        out_t = fn(xt, yt)
        _assert_close(out, out_t)
        seed = [[0.3, -0.7, 1.2], [0.5, 0.9, -0.4]]
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_close(x.grad, xt.grad)
        _assert_close(y.grad, yt.grad)
        assert nb.gradcheck(fn, (x, y))

    def test_pow_zero_domain_edge_cases(self):
        # Scalar exponent 0 at x=0 -> grad is exact 0.0, not nan.
        x, xt = _pair([0.0, 2.0, -3.0])
        (x ** 0).backward(nb.ones(3, dtype=dd.float64))
        (xt ** 0).backward(torch.ones(3, dtype=torch.float64))
        _assert_close(x.grad, xt.grad)

        # Tensor pow at x=0 with y in {0, 1, 2}.
        for yvals in ([0.0, 3.0], [1.0, 3.0], [2.0, 3.0]):
            a, at = _pair([0.0, 2.0])
            b, bt = _pair(yvals)
            (a ** b).backward(nb.ones(2, dtype=dd.float64))
            (at ** bt).backward(torch.ones(2, dtype=torch.float64))
            _assert_close(a.grad, at.grad, label=f"gx y={yvals}")
            _assert_close(b.grad, bt.grad, label=f"gy y={yvals}")


class TestShapeOps:
    lesson = "nabla-shape-ops"

    def test_reshape_view_permute_transpose_squeeze_unsqueeze_expand(self):
        raw = [
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]],
            [[-0.2, 0.4, -0.6, 0.8], [1.3, -0.5, 0.7, -0.9], [0.2, 1.1, -0.3, 0.6]],
        ]
        x, xt = _pair(raw)  # (2, 3, 4)

        def fn(t):
            # Non-involution 3-D permute (2, 0, 1) -> (4, 2, 3)!
            p = t.permute(2, 0, 1).transpose(0, 2)  # (3, 2, 4)
            u = p.unsqueeze(1).squeeze(1)
            r = u.reshape(6, 4).view(3, 2, 4)
            return r.flatten(1)  # (3, 8)

        out = fn(x)
        out_t = fn(xt)
        _assert_close(out, out_t)
        seed = [[float(i * 8 + j + 1) * 0.1 for j in range(8)] for i in range(3)]
        out.backward(nb.tensor(seed, dtype=dd.float64))
        out_t.backward(torch.tensor(seed, dtype=torch.float64))
        _assert_close(x.grad, xt.grad)
        assert nb.gradcheck(fn, x)

        # Expand with new leading axis and singleton stretch.
        v, vt = _pair([[1.0], [2.0], [3.0]])  # (3, 1)
        e = v.expand(2, 3, 4)
        et = vt.expand(2, 3, 4)
        w = [[[(i + 1) * 0.2 + j * 0.3 + k * 0.1 for k in range(4)] for j in range(3)] for i in range(2)]
        e.backward(nb.tensor(w, dtype=dd.float64))
        et.backward(torch.tensor(w, dtype=torch.float64))
        _assert_close(v.grad, vt.grad)
        assert nb.gradcheck(lambda t: t.expand(2, 3, 4), v)

        # 0-D permute(()) matches PyTorch 2.15.
        s, st = _pair(2.5)
        s.permute(()).backward()
        st.permute(()).backward()
        _assert_close(s.grad, st.grad)


class TestSumMean:
    lesson = "nabla-sum-mean"

    def test_sum_and_mean_all_variants(self):
        raw = [
            [[1.0, -2.0, 3.5, 0.5], [0.2, 4.1, -1.3, 2.2], [-0.7, 0.9, 1.4, -2.5]],
            [[2.1, 0.3, -1.1, 1.8], [-3.0, 1.2, 0.4, -0.6], [0.8, -1.5, 2.7, 0.1]],
        ]  # (2, 3, 4)
        for dim, keepdim in [(None, False), (1, False), (1, True), (-1, False), ((0, 2), False), ((0, 2), True)]:
            x, xt = _pair(raw)
            out = x.sum(dim=dim, keepdim=keepdim) + x.mean(dim=dim, keepdim=keepdim) * 2.0
            out_t = xt.sum(dim=dim, keepdim=keepdim) + xt.mean(dim=dim, keepdim=keepdim) * 2.0
            _assert_close(out, out_t)
            seed = nb.ones_like(out)
            out.backward(seed)
            out_t.backward(torch.ones_like(out_t))
            _assert_close(x.grad, xt.grad, label=f"dim={dim} keepdim={keepdim}")
        assert nb.gradcheck(lambda t: t.sum(dim=(0, 2)) + t.mean(dim=1).sum(), nb.tensor(raw, dtype=dd.float64, requires_grad=True))


class TestMaxReluWhere:
    lesson = "nabla-max-relu-where"

    def test_amax_ties_and_max_dim_single_argmax(self):
        raw = [[1.0, 3.0, 3.0], [2.0, 2.0, 2.0]]
        x1, xt1 = _pair(raw)
        x1.amax(dim=1).sum().backward()
        xt1.amax(dim=1).sum().backward()
        _assert_close(x1.grad, xt1.grad, label="amax ties")

        x2, xt2 = _pair(raw)
        x2.max(dim=1).values.sum().backward()
        xt2.max(dim=1).values.sum().backward()
        _assert_close(x2.grad, xt2.grad, label="max(dim) single argmax")

        x3, xt3 = _pair(raw)
        x3.amax(dim=0, keepdim=True).sum().backward()
        xt3.amax(dim=0, keepdim=True).sum().backward()
        _assert_close(x3.grad, xt3.grad, label="amax keepdim")

        with pytest.raises(TypeError):
            x3.max(dim=None, keepdim=True)

    def test_maximum_minimum_relu_where_masked_fill(self):
        # Ties in maximum/minimum -> split g/2.
        a, at = _pair([1.0, 3.0, 5.0])
        b, bt = _pair([2.0, 3.0, 4.0])
        nb.maximum(a, b).sum().backward()
        torch.maximum(at, bt).sum().backward()
        _assert_close(a.grad, at.grad, label="maximum a")
        _assert_close(b.grad, bt.grad, label="maximum b")

        a2, at2 = _pair([1.0, 3.0, 5.0])
        b2, bt2 = _pair([2.0, 3.0, 4.0])
        nb.minimum(a2, b2).sum().backward()
        torch.minimum(at2, bt2).sum().backward()
        _assert_close(a2.grad, at2.grad, label="minimum a")
        _assert_close(b2.grad, bt2.grad, label="minimum b")

        # relu'(0) == 0.
        r, rt = _pair([-2.0, 0.0, 3.5])
        r.relu().sum().backward()
        rt.relu().sum().backward()
        _assert_close(r.grad, rt.grad, label="relu at 0")

        # Comparisons carry no grad; where & masked_fill.
        w1, wt1 = _pair([[1.5, -0.5, 2.0], [-1.0, 0.8, 3.0]])
        w2, wt2 = _pair([[0.2, 1.1, -0.4], [2.5, -0.3, 0.9]])
        cond = w1 > 0.0
        assert cond.requires_grad is False
        cond_t = wt1 > 0.0
        y = nb.where(cond, w1 * 2.0, w2 * 3.0) + w1.masked_fill(w2 < 0.0, -5.0)
        yt = torch.where(cond_t, wt1 * 2.0, wt2 * 3.0) + wt1.masked_fill(wt2 < 0.0, -5.0)
        y.sum().backward()
        yt.sum().backward()
        _assert_close(w1.grad, wt1.grad, label="where/masked_fill w1")
        _assert_close(w2.grad, wt2.grad, label="where/masked_fill w2")
        assert nb.gradcheck(lambda u, v: nb.where(u > 0.1, u * 2.0, v * 3.0), (w1, w2))


class TestMatmul:
    lesson = "nabla-matmul"

    def test_matmul_1d_2d_batched_broadcast(self):
        rng = random.Random(42)

        def rand_nested(shape):
            if not shape:
                return rng.uniform(-1.0, 1.0)
            return [rand_nested(shape[1:]) for _ in range(shape[0])]

        cases = [
            ((4,), (4,)),
            ((4,), (4, 3)),
            ((2, 4), (4,)),
            ((2, 3), (3, 5)),
            ((2, 1, 3, 4), (3, 4, 2)),
        ]
        for sa, sb in cases:
            a, at = _pair(rand_nested(sa))
            b, bt = _pair(rand_nested(sb))
            out = a @ b
            out_t = at @ bt
            _assert_close(out, out_t, label=f"fwd {sa}@{sb}")
            w_raw = rand_nested(out.shape)
            out.backward(nb.tensor(w_raw, dtype=dd.float64))
            out_t.backward(torch.tensor(w_raw, dtype=torch.float64))
            _assert_close(a.grad, at.grad, label=f"ga {sa}@{sb}")
            _assert_close(b.grad, bt.grad, label=f"gb {sa}@{sb}")
            assert nb.gradcheck(lambda u, v: u @ v, (a, b))


class TestIndexing:
    lesson = "nabla-indexing"

    def test_basic_slices_advanced_repeated_and_gather(self):
        raw = [[float(i * 4 + j + 1) * 0.3 for j in range(4)] for i in range(5)]

        # 1. Basic slicing (steps, ints, None, ...).
        x, xt = _pair(raw)
        y = x[1:5:2, 1:4].sum() + x[0, None, 0:3].sum()
        yt = xt[1:5:2, 1:4].sum() + xt[0, None, 0:3].sum()
        y.backward()
        yt.backward()
        _assert_close(x.grad, xt.grad, label="basic slice")
        assert nb.gradcheck(lambda t: t[1:5:2, 1:4], x)

        # 2. Integer tensor indexing with repeated indices (embedding lookup!).
        E, Et = _pair(raw)
        idx_vals = [[0, 2, 0], [2, 4, 0]]
        idx_nb = nb.tensor(idx_vals, dtype=dd.int64)
        idx_pt = torch.tensor(idx_vals, dtype=torch.long)
        out = E[idx_nb]
        out_t = Et[idx_pt]
        _assert_close(out, out_t)
        w = [[[0.1 * (i * 12 + j * 4 + k + 1) for k in range(4)] for j in range(3)] for i in range(2)]
        out.backward(nb.tensor(w, dtype=dd.float64))
        out_t.backward(torch.tensor(w, dtype=torch.float64))
        _assert_close(E.grad, Et.grad, label="repeated index")
        assert nb.gradcheck(lambda t: t[idx_nb], E)

        # 3. Mixed slice + repeated tensor index.
        m, mt = _pair(raw)
        col_idx = nb.tensor([1, 1, 3], dtype=dd.int64)
        col_idx_t = torch.tensor([1, 1, 3], dtype=torch.long)
        (m[1:4, col_idx] * 2.0).sum().backward()
        (mt[1:4, col_idx_t] * 2.0).sum().backward()
        _assert_close(m.grad, mt.grad, label="mixed slice+tensor")

        # 4. Bool mask indexing.
        b, bt = _pair(raw)
        mask = b > 2.0
        mask_t = bt > 2.0
        (b[mask] ** 2).sum().backward()
        (bt[mask_t] ** 2).sum().backward()
        _assert_close(b.grad, bt.grad, label="bool mask")

        # 5. gather with repeated indices.
        g, gt = _pair(raw)
        g_idx = nb.tensor([[0, 0, 3], [2, 1, 2], [3, 3, 3], [1, 0, 1], [0, 2, 2]], dtype=dd.int64)
        g_idx_t = torch.tensor([[0, 0, 3], [2, 1, 2], [3, 3, 3], [1, 0, 1], [0, 2, 2]], dtype=torch.long)
        res = g.gather(1, g_idx)
        res_t = gt.gather(1, g_idx_t)
        _assert_close(res, res_t)
        res.sum().backward()
        res_t.sum().backward()
        _assert_close(g.grad, gt.grad, label="gather")
        assert nb.gradcheck(lambda t: t.gather(1, g_idx), g)


class TestCatStackSplit:
    lesson = "nabla-cat-stack-split"

    def test_cat_stack_and_multi_output_split_unbind(self):
        a, at = _pair([[1.0, 2.0], [3.0, 4.0]])
        b, bt = _pair([[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]])
        c = nb.cat([a, b], dim=1)
        ct = torch.cat([at, bt], dim=1)
        _assert_close(c, ct)
        (c ** 2).sum().backward()
        (ct ** 2).sum().backward()
        _assert_close(a.grad, at.grad)
        _assert_close(b.grad, bt.grad)

        s1, s1t = _pair([1.0, 2.0, 3.0])
        s2, s2t = _pair([4.0, 5.0, 6.0])
        st = nb.stack([s1, s2], dim=1)
        stt = torch.stack([s1t, s2t], dim=1)
        _assert_close(st, stt)
        (st * nb.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=dd.float64)).sum().backward()
        (stt * torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)).sum().backward()
        _assert_close(s1.grad, s1t.grad)
        _assert_close(s2.grad, s2t.grad)

        # Multi-output SplitBackward: shared single Node, distinct output_nr / input_nr!
        x, xt = _pair([[1.0, 2.0, 3.0, 4.0, 5.0], [6.0, 7.0, 8.0, 9.0, 10.0]])
        p0, p1, p2 = x.split([2, 1, 2], dim=1)
        assert p0.grad_fn is p1.grad_fn is p2.grad_fn
        assert isinstance(p0.grad_fn, nb.SplitBackward)
        assert (p0.output_nr, p1.output_nr, p2.output_nr) == (0, 1, 2)
        # Leave p1 unused to test None-slot zero filling; use p0 twice to test fan-out on slot 0!
        loss = (p0 * 2.0).sum() + (p0 * 3.0).sum() + (p2 * 7.0).sum()
        loss.backward()
        q0, _q1, q2 = xt.split([2, 1, 2], dim=1)
        ((q0 * 2.0).sum() + (q0 * 3.0).sum() + (q2 * 7.0).sum()).backward()
        _assert_close(x.grad, xt.grad, label="split multi-output")

        # Multi-output UnbindBackward + chunk.
        u, ut = _pair([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        r0, r1, r2 = u.unbind(dim=0)
        assert r0.grad_fn is r1.grad_fn is r2.grad_fn
        assert (r0.output_nr, r1.output_nr, r2.output_nr) == (0, 1, 2)
        ((r0 * 1.5).sum() + (r2 * -2.0).sum()).backward()
        t0, _t1, t2 = ut.unbind(dim=0)
        ((t0 * 1.5).sum() + (t2 * -2.0).sum()).backward()
        _assert_close(u.grad, ut.grad, label="unbind multi-output")

        assert nb.gradcheck(lambda t: nb.cat(t.chunk(3, dim=1), dim=1) * 2.0, x)


class TestNonlinearLosses:
    lesson = "nabla-nonlinear-losses"

    def test_tanh_sigmoid_logsumexp_log_softmax_cross_entropy(self):
        raw = [[0.7, -1.2, 2.3, 0.1], [-0.5, 1.8, -2.1, 0.9]]
        x, xt = _pair(raw)
        y = x.tanh().sum() + x.sigmoid().sum() + x.logsumexp(dim=1).sum() + (x.log_softmax(dim=1) * 0.5).sum()
        yt = xt.tanh().sum() + xt.sigmoid().sum() + xt.logsumexp(dim=1).sum() + (xt.log_softmax(dim=1) * 0.5).sum()
        _assert_close(y, yt)
        y.backward()
        yt.backward()
        _assert_close(x.grad, xt.grad)

        assert nb.gradcheck(lambda t: t.tanh(), x)
        assert nb.gradcheck(lambda t: t.sigmoid(), x)
        assert nb.gradcheck(lambda t: t.logsumexp(dim=1), x)
        assert nb.gradcheck(lambda t: t.log_softmax(dim=1), x)

        # Numerical stability at large magnitudes.
        big, big_t = _pair([[1000.0, 999.0, 1001.0], [-1000.0, -999.0, -1001.0]])
        _assert_close(big.logsumexp(dim=1), big_t.logsumexp(dim=1))
        _assert_close(big.log_softmax(dim=1), big_t.log_softmax(dim=1))
        _assert_close(nb.tensor([-50.0, 0.0, 50.0], dtype=dd.float64).sigmoid(), torch.tensor([-50.0, 0.0, 50.0], dtype=torch.float64).sigmoid())

        # Cross entropy on 3-D (B, T, V) logits.
        logits_raw = [
            [[0.5, -0.2, 1.1, 0.3], [-1.0, 0.4, 0.8, -0.5]],
            [[0.2, 1.3, -0.7, 0.0], [0.9, -0.3, 0.1, 1.2]],
        ]
        targets_raw = [[2, 1], [0, 3]]
        z, zt = _pair(logits_raw)
        tgt = nb.tensor(targets_raw, dtype=dd.int64)
        tgt_t = torch.tensor(targets_raw, dtype=torch.long)
        loss = nb.cross_entropy(z, tgt)
        loss_t = F.cross_entropy(zt.reshape(-1, 4), tgt_t.reshape(-1))
        _assert_close(loss, loss_t)
        loss.backward()
        loss_t.backward()
        _assert_close(z.grad, zt.grad)
        assert nb.gradcheck(lambda t: nb.cross_entropy(t, tgt), z)


class TestCustomFunction:
    lesson = "nabla-custom-function"

    def test_custom_function_single_and_multi_output(self):
        class CubeScale(nb.Function):
            @staticmethod
            def forward(ctx, x, scale):
                ctx.save_for_backward(x)
                ctx.scale = scale
                return nb.Tensor(x.data ** 3 * scale)

            @staticmethod
            def backward(ctx, grad_out):
                (x,) = ctx.saved_tensors
                return grad_out * (3.0 * ctx.scale * (x ** 2)), None

        x, xt = _pair([[0.5, -1.2], [2.1, -0.3]])
        y = CubeScale.apply(x, 2.5)
        yt = (xt ** 3) * 2.5
        _assert_close(y, yt)
        y.sum().backward()
        yt.sum().backward()
        _assert_close(x.grad, xt.grad)
        assert nb.gradcheck(lambda t: CubeScale.apply(t, 2.5), x)

        class SplitSumDiff(nb.Function):
            @staticmethod
            def forward(ctx, a, b):
                return nb.Tensor(a.data + b.data), nb.Tensor(a.data - b.data)

            @staticmethod
            def backward(ctx, g_sum, g_diff):
                ga = (g_sum if g_sum is not None else 0.0) + (g_diff if g_diff is not None else 0.0)
                gb = (g_sum if g_sum is not None else 0.0) - (g_diff if g_diff is not None else 0.0)
                return ga, gb

        a, at = _pair([1.0, 2.0])
        b, bt = _pair([3.0, -1.0])
        s, d = SplitSumDiff.apply(a, b)
        assert s.grad_fn is d.grad_fn
        assert (s.output_nr, d.output_nr) == (0, 1)
        ((s * 2.0).sum() + (d * 5.0).sum()).backward()
        (((at + bt) * 2.0).sum() + ((at - bt) * 5.0).sum()).backward()
        _assert_close(a.grad, at.grad)
        _assert_close(b.grad, bt.grad)


class TestRnnBackward:
    lesson = "nabla-rnn-backward"

    def test_rnn_matches_backprop_by_hand_and_torch_and_trains(self):
        import backprop as bp

        rng = random.Random(7)
        B, T, V, D, H = 2, 4, 5, 4, 6
        params_nb = nb.init_rnn_params(V, D, H, rng, dtype=dd.float64)
        tokens_list = [[0, 1, 2, 3], [2, 0, 4, 1]]
        targets_list = [[1, 2, 3, 4], [0, 4, 1, 2]]
        h0_list = [[rng.gauss(0.0, 0.2) for _ in range(H)] for _ in range(B)]

        # 1. nabla forward + backward.
        tokens_nb = nb.tensor(tokens_list, dtype=dd.int64)
        targets_nb = nb.tensor(targets_list, dtype=dd.int64)
        h0_nb = nb.tensor(h0_list, dtype=dd.float64, requires_grad=True)
        loss_nb, h_last_nb = nb.rnn_loss(tokens_nb, targets_nb, h0_nb, params_nb)
        loss_nb.backward()

        # 2. backprop-by-hand manual BPTT oracle.
        params_np = {k: v.tolist() for k, v in params_nb.items()}
        loss_bp, grads_bp, h_last_bp = bp.rnn_loss_and_grads(
            tokens_list, targets_list, h0_list, params_np
        )
        assert math.isclose(loss_nb.item(), loss_bp, rel_tol=RTOL, abs_tol=ATOL)
        _assert_close(h_last_nb, h_last_bp.tolist(), label="h_last vs backprop")
        for k in ("E", "W", "U", "b", "V", "c"):
            _assert_close(params_nb[k].grad, grads_bp[k].tolist(), label=f"grad {k} vs backprop")

        # 3. torch.autograd float64 oracle.
        params_pt = {
            k: torch.tensor(v.tolist(), dtype=torch.float64, requires_grad=True)
            for k, v in params_nb.items()
        }
        h0_pt = torch.tensor(h0_list, dtype=torch.float64, requires_grad=True)
        tokens_pt = torch.tensor(tokens_list, dtype=torch.long)
        targets_pt = torch.tensor(targets_list, dtype=torch.long)
        h = h0_pt
        steps_pt = []
        for t in range(T):
            x = params_pt["E"][tokens_pt[:, t]]
            h = torch.tanh(x @ params_pt["W"] + h @ params_pt["U"] + params_pt["b"])
            steps_pt.append(h @ params_pt["V"] + params_pt["c"])
        logits_pt = torch.stack(steps_pt, dim=1)
        loss_pt = F.cross_entropy(logits_pt.reshape(-1, V), targets_pt.reshape(-1))
        loss_pt.backward()
        _assert_close(loss_nb, loss_pt, label="loss vs torch")
        _assert_close(h0_nb.grad, h0_pt.grad, label="h0.grad vs torch")
        for k in ("E", "W", "U", "b", "V", "c"):
            _assert_close(params_nb[k].grad, params_pt[k].grad, label=f"grad {k} vs torch")

        # 4. Training drives loss down cleanly.
        train_params = nb.init_rnn_params(V, D, H, random.Random(11), dtype=dd.float64)
        losses = nb.train_rnn_sgd(train_params, tokens_nb, targets_nb, steps=25, lr=0.4)
        assert losses[-1] < losses[0] * 0.5


# =====================================================================================
# Module 4: nabla-internals (orders 160..270)
# =====================================================================================


class TestReadyQueue:
    lesson = "nabla-ready-queue"

    def test_input_buffer_ready_queue_and_dependencies(self):
        # ReadyQueue pops highest sequence_nr first.
        n1 = nb.Node()
        n2 = nb.Node()
        n3 = nb.Node()
        rq = nb.ReadyQueue()
        rq.push(n1)
        rq.push(n3)
        rq.push(n2)
        assert [rq.pop(), rq.pop(), rq.pop()] == [n3, n2, n1]

        # InputBuffer merges multiple contributions on the same slot.
        buf = nb.InputBuffer(2)
        buf.add(0, nb.tensor([1.0, 2.0], dtype=dd.float64))
        buf.add(0, nb.tensor([3.0, 4.0], dtype=dd.float64))
        buf.add(1, nb.tensor([5.0, 6.0], dtype=dd.float64))
        g0, g1 = buf.to_tuple()
        _assert_close(g0, [4.0, 6.0])
        _assert_close(g1, [5.0, 6.0])

        # Dependency counts on a diamond.
        x = nb.tensor(2.0, dtype=dd.float64, requires_grad=True)
        u = x * 2.0
        v = x * 3.0
        z = u + v
        deps = nb.compute_dependencies([z.grad_fn])
        assert deps[z.grad_fn] == 0
        assert deps[u.grad_fn] == 1
        assert deps[v.grad_fn] == 1
        assert deps[x._grad_accumulator] == 2

    def test_ten_thousand_node_chain_no_recursion(self):
        # 10,000-node chain on 0-d scalar tensor — exceeds Python's 1,000 recursion limit!
        x = nb.tensor(0.5, dtype=dd.float64, requires_grad=True)
        y = x
        for _ in range(10_000):
            y = y + 1.0
        y.backward()
        _assert_close(y, 10000.5)
        _assert_close(x.grad, 1.0)

    def test_all_none_intermediate_propagates_zero_deps(self):
        # Regression: an intermediate node receiving all-None grads must still decrement deps of its children.
        class DropFirst(nb.Function):
            @staticmethod
            def forward(ctx, u, v):
                return nb.Tensor(v.data.clone())

            @staticmethod
            def backward(ctx, g):
                return None, g

        a = nb.tensor([2.0, -3.0, 4.0], dtype=dd.float64, requires_grad=True)
        h = a * 2.0
        u = h + 1.0
        out = (DropFirst.apply(u, a) + h * 3.0).sum()
        out.backward()

        class DropFirstTorch(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u_t, v_t):
                return v_t.clone()

            @staticmethod
            def backward(ctx, g_t):
                return None, g_t

        at = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float64, requires_grad=True)
        ht = at * 2.0
        ut = ht + 1.0
        (DropFirstTorch.apply(ut, at) + ht * 3.0).sum().backward()
        _assert_close(a.grad, at.grad)
        _assert_close(a.grad, [7.0, 7.0, 7.0])


class TestGraphLifetime:
    lesson = "nabla-graph-lifetime"

    def test_freed_after_backward_and_retain_graph(self):
        x = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        y = (x * x).sum()
        y.backward()
        _assert_close(x.grad, [4.0, 6.0])
        with pytest.raises(RuntimeError, match="second time|freed"):
            y.backward()

        # With retain_graph=True, a second pass succeeds and accumulates into .grad!
        x2 = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        y2 = (x2 * x2).sum()
        y2.backward(retain_graph=True)
        _assert_close(x2.grad, [4.0, 6.0])
        y2.backward(retain_graph=False)
        _assert_close(x2.grad, [8.0, 12.0])
        with pytest.raises(RuntimeError, match="second time|freed"):
            y2.backward()

        # AddBackward saves no tensors, so a second pass succeeds like PyTorch 2.15.
        x3 = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        y3 = (x3 + 1.0).sum()
        y3.backward()
        y3.backward()
        _assert_close(x3.grad, [2.0, 2.0])


class TestNoGradDetach:
    lesson = "nabla-no-grad-detach"

    def test_no_grad_enable_grad_detach_requires_grad(self):
        x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        assert nb.is_grad_enabled() is True
        with nb.no_grad():
            assert nb.is_grad_enabled() is False
            y = x * 3.0 + 1.0
            assert y.requires_grad is False
            assert y.grad_fn is None
            with nb.enable_grad():
                assert nb.is_grad_enabled() is True
                z = x * 2.0
                assert z.requires_grad is True
                assert z.grad_fn is not None
            assert nb.is_grad_enabled() is False
        assert nb.is_grad_enabled() is True

        # detach stops gradient flow and shares storage (and version counter).
        a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        b = a * 2.0
        d = b.detach()
        assert d.is_leaf is True
        assert d.requires_grad is False
        assert d.grad_fn is None
        assert d.data._storage is b.data._storage
        out = (a * d).sum()
        out.backward()
        _assert_close(a.grad, [4.0, 6.0])  # d treated as constant [4, 6]

        # requires_grad_ rules.
        leaf = nb.tensor([1.0, 2.0], dtype=dd.float64)
        assert leaf.requires_grad_(True) is leaf
        assert leaf.requires_grad is True
        non_leaf = leaf * 2.0
        with pytest.raises(RuntimeError, match="leaf"):
            non_leaf.requires_grad_(False)
        int_t = nb.tensor([1, 2], dtype=dd.int64)
        with pytest.raises(RuntimeError, match="floating"):
            int_t.requires_grad_(True)


class TestVersionCounters:
    lesson = "nabla-version-counters"

    def test_leaf_refusal_and_no_grad_allowance(self):
        x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        with pytest.raises(RuntimeError, match="leaf"):
            x.add_(1.0)
        with pytest.raises(RuntimeError, match="leaf"):
            x *= 2.0
        with nb.no_grad():
            x.add_(1.0)
        _assert_close(x, [2.0, 3.0])

    def test_non_leaf_inplace_valid_and_stale_saved_tensor_errors(self):
        # 1. Valid non-leaf in-place (y not saved by any earlier op).
        x, xt = _pair([2.0, 3.0])
        y = x * 2.0
        old_fn = y.grad_fn
        y.add_(5.0)
        assert y.grad_fn is not old_fn
        y.sum().backward()
        yt = xt * 2.0
        yt.add_(5.0)
        yt.sum().backward()
        _assert_close(x.grad, xt.grad)

        # 2. Valid non-leaf y.mul_(z) with z requiring grad.
        x2, xt2 = _pair([2.0, 3.0])
        z2, zt2 = _pair([4.0, 5.0])
        y2 = x2 + 1.0
        y2.mul_(z2)
        y2.sum().backward()
        yt2 = xt2 + 1.0
        yt2.mul_(zt2)
        yt2.sum().backward()
        _assert_close(x2.grad, xt2.grad)
        _assert_close(z2.grad, zt2.grad)

        # 3. Stale saved tensor via direct in-place on saved intermediate.
        a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        b = a * 2.0
        c = b * b  # saves b at version 0
        b.add_(1.0)  # bumps b.data._version to 1
        with pytest.raises(RuntimeError, match="inplace"):
            c.sum().backward()

        # 4. Stale saved tensor via detached tensor sharing storage!
        w = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        e = w.exp()  # ExpBackward saves e at version 0
        e.detach().add_(1.0)  # mutates shared storage -> bumps version to 1
        with pytest.raises(RuntimeError, match="inplace"):
            e.sum().backward()

        # 5. Self-aliasing y.mul_(y) and y.div_(y) must trigger stale-version RuntimeError (PyTorch 2.15).
        for op in ("mul_", "div_"):
            s = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
            t = s + 1.0
            getattr(t, op)(t)
            with pytest.raises(RuntimeError, match="inplace"):
                t.sum().backward()


class TestGradFunction:
    lesson = "nabla-grad-function"

    def test_grad_leaf_nonleaf_allow_unused_and_pruning(self):
        # Leaf and non-leaf inputs, does not populate .grad!
        x, xt = _pair([2.0, 3.0])
        y = x * 2.0
        yt = xt * 2.0
        z = (y ** 2).sum()
        zt = (yt ** 2).sum()

        (gy,) = nb.grad(z, y, retain_graph=True)
        (gyt,) = torch.autograd.grad(zt, yt, retain_graph=True)
        _assert_close(gy, gyt)
        assert x.grad is None

        gx, gy2 = nb.grad(z, (x, y), retain_graph=True)
        gxt, gy2t = torch.autograd.grad(zt, (xt, yt), retain_graph=True)
        _assert_close(gx, gxt)
        _assert_close(gy2, gy2t)
        assert x.grad is None

        # Unused input error vs allow_unused=True.
        unused = nb.tensor([5.0, 6.0], dtype=dd.float64, requires_grad=True)
        with pytest.raises(RuntimeError, match="allow_unused"):
            nb.grad(z, (x, unused), retain_graph=True)
        gx_ok, g_unused = nb.grad(z, (x, unused), allow_unused=True)
        _assert_close(gx_ok, gxt)
        assert g_unused is None

        # Subgraph pruning proof: unused branch's custom Function backward runs 0 times!
        calls = {"unused": 0, "used": 0}

        class Spy(nb.Function):
            @staticmethod
            def forward(ctx, t, tag):
                ctx.tag = tag
                return nb.Tensor(t.data.clone())

            @staticmethod
            def backward(ctx, g):
                calls[ctx.tag] += 1
                return g, None

        a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        b = nb.tensor([3.0, 4.0], dtype=dd.float64, requires_grad=True)
        out = (Spy.apply(a, "used") * 2.0 + Spy.apply(b, "unused") * 5.0).sum()
        (ga,) = nb.grad(out, a)
        _assert_close(ga, [2.0, 2.0])
        assert calls["used"] == 1
        assert calls["unused"] == 0


class TestCreateGraph:
    lesson = "nabla-create-graph"

    def test_second_and_third_derivatives_and_hvp(self):
        # f(x) = sum(x^4) -> f'(x) = 4x^3 -> f''(x) = 12x^2 -> f'''(x) = 24x
        x = nb.tensor([2.0, -1.5], dtype=dd.float64, requires_grad=True)
        y = (x ** 4).sum()
        (g1,) = nb.grad(y, x, create_graph=True)
        assert g1.requires_grad is True
        _assert_close(g1, [32.0, -13.5])
        (g2,) = nb.grad(g1.sum(), x, create_graph=True)
        _assert_close(g2, [48.0, 27.0])
        (g3,) = nb.grad(g2.sum(), x)
        _assert_close(g3, [48.0, -36.0])

        # backward(create_graph=True) out-of-place accumulation on leaves.
        a = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        (a ** 3).sum().backward(create_graph=True)
        (a ** 2).sum().backward(create_graph=True)
        (a2,) = nb.grad(a.grad.sum(), a)
        _assert_close(a2, [14.0, 20.0])  # 6a + 2

        # Double backward through nonlinear ops + broadcasting vs PyTorch.
        raw = [[1.0, -0.5, 0.7], [0.3, 1.2, -0.8]]
        for name, fn_nb, fn_pt in [
            ("tanh", lambda t: t.tanh().pow(2).sum() if hasattr(t, "pow") else (t.tanh() ** 2).sum(), lambda t: t.tanh().pow(2).sum()),
            ("sigmoid", lambda t: (t.sigmoid() ** 2).sum(), lambda t: t.sigmoid().pow(2).sum()),
            ("logsumexp", lambda t: (t.logsumexp(dim=-1) ** 2).sum(), lambda t: t.logsumexp(dim=-1).pow(2).sum()),
            ("relu", lambda t: (t.relu() ** 2).sum(), lambda t: t.relu().pow(2).sum()),
        ]:
            u, ut = _pair(raw)
            (g1_nb,) = nb.grad(fn_nb(u), u, create_graph=True)
            (g2_nb,) = nb.grad(g1_nb.sum(), u)
            (g1_pt,) = torch.autograd.grad(fn_pt(ut), ut, create_graph=True)
            (g2_pt,) = torch.autograd.grad(g1_pt.sum(), ut)
            _assert_close(g2_nb, g2_pt, label=f"2nd deriv {name}")

        # HVP checked against finite differences of the gradient AND PyTorch!
        def quad_nl(t):
            return (t.tanh() ** 2).sum() + 0.5 * ((t * t).sum() ** 2)

        def quad_nl_pt(t):
            return (t.tanh() ** 2).sum() + 0.5 * ((t * t).sum() ** 2)

        x0 = nb.tensor([0.7, -1.1, 0.4], dtype=dd.float64)
        v0 = nb.tensor([0.3, 0.8, -0.5], dtype=dd.float64)
        _g_nb, hv_nb = nb.hvp(quad_nl, x0, v0)
        x0_pt = torch.tensor([0.7, -1.1, 0.4], dtype=torch.float64)
        v0_pt = torch.tensor([0.3, 0.8, -0.5], dtype=torch.float64)
        _, hv_pt = torch.autograd.functional.hvp(quad_nl_pt, x0_pt, v0_pt)
        _assert_close(hv_nb, hv_pt, label="hvp vs torch")

        # Finite-difference check on HVP: (grad(x + eps*v) - grad(x - eps*v)) / (2*eps)
        eps = 1e-6
        xp = nb.Tensor(x0.data + v0.data * eps, requires_grad=True)
        xm = nb.Tensor(x0.data - v0.data * eps, requires_grad=True)
        (gp,) = nb.grad(quad_nl(xp), xp)
        (gm,) = nb.grad(quad_nl(xm), xm)
        hv_fd = (gp.data - gm.data) / (2.0 * eps)
        _assert_close(hv_nb, hv_fd, rtol=1e-6, atol=1e-6, label="hvp vs fd")
        assert nb.gradgradcheck(quad_nl, nb.tensor([0.7, -1.1, 0.4], dtype=dd.float64, requires_grad=True))

        # Multi-input gradgradcheck (cross-partial derivatives).
        a_gg = nb.tensor([0.6, -0.9], dtype=dd.float64, requires_grad=True)
        b_gg = nb.tensor([-0.4, 1.2], dtype=dd.float64, requires_grad=True)
        assert nb.gradgradcheck(lambda u, v: ((u * v).tanh() + (u ** 2) * v).sum(), (a_gg, b_gg))

        # Linear / zero-Hessian functions must return zero HVP instead of crashing.
        c_const = nb.tensor([2.0, -3.5, 1.5], dtype=dd.float64)
        c_req = nb.tensor([2.0, -3.5, 1.5], dtype=dd.float64, requires_grad=True)
        c_pt = torch.tensor([2.0, -3.5, 1.5], dtype=torch.float64)
        for lin_nb in (lambda t: (t * c_const).sum(), lambda t: (t * c_req).sum()):
            g_lin, hv_lin = nb.hvp(lin_nb, x0, v0)
            _, hv_lin_pt = torch.autograd.functional.hvp(
                lambda t: (t * c_pt).sum(), x0_pt, v0_pt
            )
            assert g_lin.requires_grad is False and hv_lin.requires_grad is False
            _assert_close(g_lin, c_pt, label="linear hvp grad")
            _assert_close(hv_lin, hv_lin_pt, label="linear hvp zero hessian")


class TestHooks:
    lesson = "nabla-hooks"

    def test_register_hook_order_replace_remove_and_retain_grad(self):
        # Replacement hook + observer hook returning None.
        x = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        y = x * 3.0
        log = []
        y.register_hook(lambda g: (log.append(g.tolist()), g * 10.0)[1])
        y.register_hook(lambda g: log.append(("seen", g.tolist())))
        y.sum().backward()
        assert log == [[1.0, 1.0], ("seen", [10.0, 10.0])]
        _assert_close(x.grad, [30.0, 30.0])

        # Leaf hook + handle.remove().
        a = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        handle = a.register_hook(lambda g: g * 10.0)
        (a * 3.0).sum().backward()
        _assert_close(a.grad, [30.0, 30.0])
        handle.remove()
        a.grad = None
        (a * 3.0).sum().backward()
        _assert_close(a.grad, [3.0, 3.0])

        # retain_grad on non-leaf (implemented as a hook; runs after user hooks like PyTorch 2.15).
        u = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
        v = u * 2.0
        v.retain_grad()
        v.register_hook(lambda g: g * 10.0)
        (v ** 2).sum().backward()
        _assert_close(v.grad, [80.0, 120.0])
        _assert_close(u.grad, [160.0, 240.0])

        # Hook returning wrong dtype must raise RuntimeError (PyTorch 2.15).
        d = nb.tensor([1.0, 2.0], dtype=dd.float64, requires_grad=True)
        d.register_hook(lambda g: nb.Tensor(g.data.to(dd.float32), requires_grad=False))
        with pytest.raises(RuntimeError, match="dtype"):
            (d * 2.0).sum().backward()


class TestForwardMode:
    lesson = "nabla-forward-mode"

    def test_jvp_matches_reverse_dot_v_and_forward_over_reverse_hvp(self):
        def f(x):
            return ((x.tanh() * 2.0 + (x * 0.3).exp()) / (x * x + 1.0)).sum()

        x = nb.tensor([[0.6, -0.8, 1.1], [-0.3, 0.9, 0.2]], dtype=dd.float64, requires_grad=True)
        v = nb.tensor([[0.5, -0.4, 0.2], [1.0, 0.3, -0.7]], dtype=dd.float64)

        primal, tangent = nb.jvp(f, x, v)
        (g,) = nb.grad(f(x), x)
        _assert_close(primal, f(x))
        _assert_close(tangent, (g * v).sum(), label="jvp == grad . v")

        # Forward-over-reverse HVP: differentiate DualTensor tangent with nb.grad!
        x_for = nb.tensor([[0.6, -0.8, 1.1], [-0.3, 0.9, 0.2]], dtype=dd.float64, requires_grad=True)
        _, tang_graph = nb.jvp(f, x_for, v)
        (hv_for,) = nb.grad(tang_graph, x_for)
        _, hv_ror = nb.hvp(f, x_for, v)
        _assert_close(hv_for, hv_ror, label="forward-over-reverse HVP")

        # Matrix multiplication JVP.
        a = nb.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float64, requires_grad=True)
        b = nb.tensor([[0.5, -1.0], [2.0, 0.3]], dtype=dd.float64, requires_grad=True)
        va = nb.tensor([[0.1, -0.2], [0.3, 0.4]], dtype=dd.float64)
        vb = nb.tensor([[-0.5, 0.2], [0.1, -0.3]], dtype=dd.float64)
        _p_mm, t_mm = nb.jvp(lambda u, w: (u @ w).sum(), (a, b), (va, vb))
        ga, gb = nb.grad((a @ b).sum(), (a, b))
        _assert_close(t_mm, (ga * va).sum() + (gb * vb).sum(), label="matmul jvp")

        # Constant Tensor exponent at x <= 0 and e == 0 must not produce NaN (PyTorch 2.15).
        xp = nb.tensor([0.0, 2.0, -2.0], dtype=dd.float64)
        vp = nb.tensor([1.0, 1.0, 1.0], dtype=dd.float64)
        ep = nb.tensor([0.0, 2.0, 2.0], dtype=dd.float64)
        pp, tp = nb.jvp(lambda t: t ** ep, xp, vp)
        _assert_close(pp, [1.0, 4.0, 4.0], label="pow tensor exp primal")
        _assert_close(tp, [0.0, 4.0, -4.0], label="pow tensor exp tangent")

        # Tuple output containing a non-DualTensor must raise TypeError (not AttributeError).
        with pytest.raises(TypeError):
            nb.jvp(lambda u: (u, 42), xp, vp)


class TestModules:
    lesson = "nabla-modules"

    def test_module_linear_embedding_vs_torch(self):
        class TinyNet(nb.Module):
            def __init__(self, rng):
                super().__init__()
                self.emb = nb.Embedding(6, 4, generator=rng, dtype=dd.float64)
                self.fc1 = nb.Linear(4, 5, generator=rng, dtype=dd.float64)
                self.fc2 = nb.Linear(5, 6, generator=rng, dtype=dd.float64)
                self.tied = self.emb.weight  # shared Parameter should appear once!

            def forward(self, idx):
                return self.fc2(self.fc1(self.emb(idx)).tanh())

        net = TinyNet(random.Random(3))
        named = dict(net.named_parameters())
        # Direct `_parameters` (`tied`) are yielded before child `_modules` (`emb`), deduplicating `emb.weight`.
        assert set(named.keys()) == {"tied", "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
        assert named["tied"] is net.emb.weight
        assert len(net.parameters()) == 5

        # Mirror in PyTorch with identical weights.
        emb_pt = nn.Embedding(6, 4, dtype=torch.float64)
        fc1_pt = nn.Linear(4, 5, dtype=torch.float64)
        fc2_pt = nn.Linear(5, 6, dtype=torch.float64)
        with torch.no_grad():
            emb_pt.weight.copy_(torch.tensor(net.emb.weight.tolist(), dtype=torch.float64))
            fc1_pt.weight.copy_(torch.tensor(net.fc1.weight.tolist(), dtype=torch.float64))
            fc1_pt.bias.copy_(torch.tensor(net.fc1.bias.tolist(), dtype=torch.float64))
            fc2_pt.weight.copy_(torch.tensor(net.fc2.weight.tolist(), dtype=torch.float64))
            fc2_pt.bias.copy_(torch.tensor(net.fc2.bias.tolist(), dtype=torch.float64))

        idx_vals = [[0, 3, 0], [2, 5, 3]]
        out_nb = net(nb.tensor(idx_vals, dtype=dd.int64))
        out_pt = fc2_pt(torch.tanh(fc1_pt(emb_pt(torch.tensor(idx_vals, dtype=torch.long)))))
        _assert_close(out_nb, out_pt)
        (out_nb ** 2).sum().backward()
        (out_pt ** 2).sum().backward()
        _assert_close(net.emb.weight.grad, emb_pt.weight.grad)
        _assert_close(net.fc1.weight.grad, fc1_pt.weight.grad)
        _assert_close(net.fc1.bias.grad, fc1_pt.bias.grad)
        _assert_close(net.fc2.weight.grad, fc2_pt.weight.grad)
        _assert_close(net.fc2.bias.grad, fc2_pt.bias.grad)

        net.zero_grad()
        assert all(p.grad is None for p in net.parameters())
        net.to(dd.float32)
        assert all(p.dtype is dd.float32 for p in net.parameters())

        # Module.__setattr__ enforces super().__init__() and Parameter/Module type checks.
        class BadParamMod(nb.Module):
            def __init__(self):
                self.w = nb.Parameter(nb.zeros(2))

        class BadChildMod(nb.Module):
            def __init__(self):
                self.sub = nb.Linear(2, 2)

        with pytest.raises(AttributeError, match="Module.__init__"):
            BadParamMod()
        with pytest.raises(AttributeError, match="Module.__init__"):
            BadChildMod()
        with pytest.raises(TypeError, match="Parameter or None"):
            net.tied = 5
        with pytest.raises(TypeError, match="Parameter or None"):
            net.tied = nb.Linear(2, 2)
        net.tied = None
        assert net._parameters["tied"] is None
        with pytest.raises(TypeError, match="Parameter or None"):
            net.tied = nb.Linear(2, 2)
        with pytest.raises(TypeError, match="Module or None"):
            net.fc1 = 5
        net.fc1 = None
        assert net._modules["fc1"] is None
        net.fc1 = nb.Parameter(nb.zeros(2))
        assert "fc1" in net._parameters and "fc1" not in net._modules


class TestOptimizers:
    lesson = "nabla-optimizers"

    def test_sgd_and_adam_match_torch_in_float64(self):
        # SGD with momentum + weight_decay.
        p_nb, p_pt = _pair([1.0, -2.0, 0.5])
        opt_nb = nb.SGD([p_nb], lr=0.1, momentum=0.9, weight_decay=0.05)
        opt_pt = torch.optim.SGD([p_pt], lr=0.1, momentum=0.9, weight_decay=0.05)
        for _ in range(5):
            opt_nb.zero_grad()
            opt_pt.zero_grad()
            ((p_nb ** 2).sum() + (p_nb * 0.3).sum()).backward()
            ((p_pt ** 2).sum() + (p_pt * 0.3).sum()).backward()
            opt_nb.step()
            opt_pt.step()
            _assert_close(p_nb, p_pt, rtol=1e-11, atol=1e-11, label="SGD")

        # Adam with weight_decay.
        q_nb, q_pt = _pair([1.0, -2.0, 0.5])
        adam_nb = nb.Adam([q_nb], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
        adam_pt = torch.optim.Adam([q_pt], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
        for _ in range(5):
            adam_nb.zero_grad()
            adam_pt.zero_grad()
            ((q_nb ** 2).sum() + (q_nb.tanh()).sum()).backward()
            ((q_pt ** 2).sum() + (q_pt.tanh()).sum()).backward()
            adam_nb.step()
            adam_pt.step()
            _assert_close(q_nb, q_pt, rtol=1e-11, atol=1e-11, label="Adam")


class TestTrainingLoop:
    lesson = "nabla-training-loop"

    def test_clip_grad_norm_and_truncated_bptt_step_for_step(self):
        # 1. clip_grad_norm_ vs torch.nn.utils.clip_grad_norm_.
        p1, p1t = _pair([3.0, 4.0])
        p2, p2t = _pair([12.0])
        p1.grad = nb.tensor([3.0, 4.0], dtype=dd.float64)
        p2.grad = nb.tensor([12.0], dtype=dd.float64)
        p1t.grad = torch.tensor([3.0, 4.0], dtype=torch.float64)
        p2t.grad = torch.tensor([12.0], dtype=torch.float64)
        norm_nb = nb.clip_grad_norm_([p1, p2], max_norm=6.5)
        norm_pt = torch.nn.utils.clip_grad_norm_([p1t, p2t], max_norm=6.5).item()
        assert math.isclose(norm_nb, norm_pt, rel_tol=RTOL, abs_tol=ATOL)
        _assert_close(p1.grad, p1t.grad)
        _assert_close(p2.grad, p2t.grad)

        # 2. Truncated BPTT step-for-step match against PyTorch!
        V, D, H = 5, 4, 6
        model = nb.RNNLanguageModel(V, D, H, generator=random.Random(19), dtype=dd.float64)
        chunks = [
            (nb.tensor([[0, 1, 2, 3]], dtype=dd.int64), nb.tensor([[1, 2, 3, 4]], dtype=dd.int64)),
            (nb.tensor([[4, 0, 1, 2]], dtype=dd.int64), nb.tensor([[0, 1, 2, 3]], dtype=dd.int64)),
            (nb.tensor([[3, 4, 0, 1]], dtype=dd.int64), nb.tensor([[4, 0, 1, 2]], dtype=dd.int64)),
        ]

        # Build identical PyTorch mirror before updating `model`.
        emb_pt = nn.Embedding(V, D, dtype=torch.float64)
        i2h_pt = nn.Linear(D, H, bias=True, dtype=torch.float64)
        h2h_pt = nn.Linear(H, H, bias=False, dtype=torch.float64)
        head_pt = nn.Linear(H, V, bias=True, dtype=torch.float64)
        with torch.no_grad():
            emb_pt.weight.copy_(torch.tensor(model.embed.weight.tolist(), dtype=torch.float64))
            i2h_pt.weight.copy_(torch.tensor(model.i2h.weight.tolist(), dtype=torch.float64))
            i2h_pt.bias.copy_(torch.tensor(model.i2h.bias.tolist(), dtype=torch.float64))
            h2h_pt.weight.copy_(torch.tensor(model.h2h.weight.tolist(), dtype=torch.float64))
            head_pt.weight.copy_(torch.tensor(model.head.weight.tolist(), dtype=torch.float64))
            head_pt.bias.copy_(torch.tensor(model.head.bias.tolist(), dtype=torch.float64))

        opt_nb = nb.Adam(model.parameters(), lr=0.05)
        losses_nb, h_last_nb = nb.train_truncated_bptt(model, chunks, opt_nb, max_grad_norm=2.0)

        pt_params = list(emb_pt.parameters()) + list(i2h_pt.parameters()) + list(h2h_pt.parameters()) + list(head_pt.parameters())
        opt_pt = torch.optim.Adam(pt_params, lr=0.05)
        h_pt = None
        losses_pt = []
        for tok_nb, tgt_nb in chunks:
            tok_pt = torch.tensor(tok_nb.tolist(), dtype=torch.long)
            tgt_pt = torch.tensor(tgt_nb.tolist(), dtype=torch.long)
            h_pt = torch.zeros((1, H), dtype=torch.float64) if h_pt is None else h_pt.detach()
            opt_pt.zero_grad()
            outs = []
            for t in range(tok_pt.shape[1]):
                h_pt = torch.tanh(i2h_pt(emb_pt(tok_pt[:, t])) + h2h_pt(h_pt))
                outs.append(head_pt(h_pt))
            loss_pt = F.cross_entropy(torch.stack(outs, dim=1).reshape(-1, V), tgt_pt.reshape(-1))
            losses_pt.append(loss_pt.item())
            loss_pt.backward()
            torch.nn.utils.clip_grad_norm_(pt_params, max_norm=2.0)
            opt_pt.step()

        for step, (ln, lp) in enumerate(zip(losses_nb, losses_pt)):
            assert math.isclose(ln, lp, rel_tol=RTOL, abs_tol=ATOL), f"chunk {step}: {ln} vs {lp}"
        _assert_close(h_last_nb, h_pt.detach())


class TestGatedCells:
    lesson = "nabla-gated-cells"

    def test_gru_cell_matches_torch_forward_and_backward(self):
        rng = random.Random(21)
        B, D, H = 2, 4, 5
        gru_nb = nb.GRUCell(D, H, generator=rng, dtype=dd.float64)
        gru_pt = nn.GRUCell(D, H, dtype=torch.float64)
        with torch.no_grad():
            gru_pt.weight_ih.copy_(torch.tensor(gru_nb.weight_ih.tolist(), dtype=torch.float64))
            gru_pt.weight_hh.copy_(torch.tensor(gru_nb.weight_hh.tolist(), dtype=torch.float64))
            gru_pt.bias_ih.copy_(torch.tensor(gru_nb.bias_ih.tolist(), dtype=torch.float64))
            gru_pt.bias_hh.copy_(torch.tensor(gru_nb.bias_hh.tolist(), dtype=torch.float64))

        x_raw = [[rng.gauss(0.0, 0.5) for _ in range(D)] for _ in range(B)]
        h_raw = [[rng.gauss(0.0, 0.5) for _ in range(H)] for _ in range(B)]
        x_nb, x_pt = _pair(x_raw)
        h_nb, h_pt = _pair(h_raw)

        out_nb = gru_nb(x_nb, h_nb)
        out_pt = gru_pt(x_pt, h_pt)
        _assert_close(out_nb, out_pt, label="GRUCell fwd")
        (out_nb ** 2).sum().backward()
        (out_pt ** 2).sum().backward()
        _assert_close(x_nb.grad, x_pt.grad, label="GRUCell dx")
        _assert_close(h_nb.grad, h_pt.grad, label="GRUCell dh")
        _assert_close(gru_nb.weight_ih.grad, gru_pt.weight_ih.grad, label="GRUCell dW_ih")
        _assert_close(gru_nb.weight_hh.grad, gru_pt.weight_hh.grad, label="GRUCell dW_hh")
        _assert_close(gru_nb.bias_ih.grad, gru_pt.bias_ih.grad, label="GRUCell db_ih")
        _assert_close(gru_nb.bias_hh.grad, gru_pt.bias_hh.grad, label="GRUCell db_hh")

    def test_lstm_cell_matches_torch_forward_and_backward(self):
        rng = random.Random(29)
        B, D, H = 2, 4, 5
        lstm_nb = nb.LSTMCell(D, H, generator=rng, dtype=dd.float64)
        lstm_pt = nn.LSTMCell(D, H, dtype=torch.float64)
        with torch.no_grad():
            lstm_pt.weight_ih.copy_(torch.tensor(lstm_nb.weight_ih.tolist(), dtype=torch.float64))
            lstm_pt.weight_hh.copy_(torch.tensor(lstm_nb.weight_hh.tolist(), dtype=torch.float64))
            lstm_pt.bias_ih.copy_(torch.tensor(lstm_nb.bias_ih.tolist(), dtype=torch.float64))
            lstm_pt.bias_hh.copy_(torch.tensor(lstm_nb.bias_hh.tolist(), dtype=torch.float64))

        x_raw = [[rng.gauss(0.0, 0.5) for _ in range(D)] for _ in range(B)]
        h_raw = [[rng.gauss(0.0, 0.5) for _ in range(H)] for _ in range(B)]
        c_raw = [[rng.gauss(0.0, 0.5) for _ in range(H)] for _ in range(B)]
        x_nb, x_pt = _pair(x_raw)
        h_nb, h_pt = _pair(h_raw)
        c_nb, c_pt = _pair(c_raw)

        hn_nb, cn_nb = lstm_nb(x_nb, (h_nb, c_nb))
        hn_pt, cn_pt = lstm_pt(x_pt, (h_pt, c_pt))
        _assert_close(hn_nb, hn_pt, label="LSTMCell fwd h")
        _assert_close(cn_nb, cn_pt, label="LSTMCell fwd c")
        ((hn_nb ** 2).sum() + (cn_nb * 0.7).sum()).backward()
        ((hn_pt ** 2).sum() + (cn_pt * 0.7).sum()).backward()
        _assert_close(x_nb.grad, x_pt.grad, label="LSTMCell dx")
        _assert_close(h_nb.grad, h_pt.grad, label="LSTMCell dh")
        _assert_close(c_nb.grad, c_pt.grad, label="LSTMCell dc")
        _assert_close(lstm_nb.weight_ih.grad, lstm_pt.weight_ih.grad, label="LSTMCell dW_ih")
        _assert_close(lstm_nb.weight_hh.grad, lstm_pt.weight_hh.grad, label="LSTMCell dW_hh")
        _assert_close(lstm_nb.bias_ih.grad, lstm_pt.bias_ih.grad, label="LSTMCell db_ih")
        _assert_close(lstm_nb.bias_hh.grad, lstm_pt.bias_hh.grad, label="LSTMCell db_hh")

    def test_train_gru_and_lstm_with_no_backward_code(self):
        tokens = nb.tensor([[0, 1, 2, 3]], dtype=dd.int64)
        targets = nb.tensor([[1, 2, 3, 0]], dtype=dd.int64)
        _, gru_losses = nb.train_gated_lm(
            "gru", 4, 4, 6, tokens, targets, steps=20, lr=0.08, generator=random.Random(5)
        )
        assert gru_losses[-1] < gru_losses[0] * 0.35

        _, lstm_losses = nb.train_gated_lm(
            "lstm", 4, 4, 6, tokens, targets, steps=20, lr=0.08, generator=random.Random(5)
        )
        assert lstm_losses[-1] < lstm_losses[0] * 0.35


warnings.filterwarnings("ignore", category=UserWarning)
