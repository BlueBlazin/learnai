"""Tests for libraries/backends/backends.py: one test class per lesson in chain order.

Every test class carries ``lesson = "<lesson-id>"`` and uses only what the library has
at that lesson, so ``check_prefix.py`` can cut each lesson's reference and verify that
the class and all earlier classes pass.
"""

import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

_LIB_DIR = Path(__file__).resolve().parent
_LIBRARIES = _LIB_DIR.parent
for _p in (_LIB_DIR, _LIBRARIES / "dyad", _LIBRARIES / "nabla"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import backends
import dyad as dd

TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.float64: torch.float64,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}
ALL_DTYPES = (dd.float32, dd.float64, dd.int64, dd.bool)
GPU_DTYPES = (dd.float32, dd.int64, dd.bool)


def _close(a, b, tol):
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def assert_matches_torch(d, t, label="", tol=None):
    assert d.shape == tuple(t.shape), f"{label}: shape {d.shape} != {tuple(t.shape)}"
    assert TORCH_DTYPE[d.dtype] == t.dtype, f"{label}: dtype {d.dtype} != {t.dtype}"
    if tol is None:
        tol = 0.0 if d.dtype.category < 2 else 1e-5 if d.dtype is dd.float32 else 1e-12
    dv, tv = d.tolist(), t.tolist()
    assert _close(dv, tv, tol), f"{label}: value mismatch\n  dyad={dv}\n  torch={tv}"


def assert_matches_dyad(a, b, label="", tol=None):
    assert a.shape == b.shape, f"{label}: shape {a.shape} != {b.shape}"
    assert a.dtype is b.dtype, f"{label}: dtype {a.dtype} != {b.dtype}"
    if tol is None:
        tol = 0.0 if a.dtype.category < 2 else 1e-5 if a.dtype is dd.float32 else 1e-12
    av, bv = a.tolist(), b.tolist()
    assert _close(av, bv, tol), f"{label}: value mismatch\n  a={av}\n  b={bv}"


def _rand_values(rng, n, dtype, int_range=(-5, 5)):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(*int_range) for _ in range(n)]
    return [round(rng.uniform(-3.0, 3.0), 3) for _ in range(n)]


def _make_pair(rng, shape, dtype, device):
    flat = _rand_values(rng, math.prod(shape), dtype)
    d = dd.tensor(flat, dtype=dtype, device=device).reshape(shape)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(shape)
    return d, t


def _make_strided_pair(rng, shape, dtype, device):
    if not shape:
        return _make_pair(rng, shape, dtype, device)
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    d, t = _make_pair(rng, big, dtype, device)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


def _require_webgpu():
    if not hasattr(backends, "webgpu_available") or not backends.webgpu_available():
        pytest.skip("WebGPU adapter not available")


# =====================================================================================
# Lesson 10: backend-numpy-memory
# =====================================================================================


class TestBackendNumpyMemory:
    lesson = "backend-numpy-memory"

    def test_device_registration_and_dtypes(self):
        dev = dd.device("numpy")
        assert isinstance(dev, backends.NumpyDevice)
        assert dev.name == "numpy"
        for dt in ALL_DTYPES:
            assert dev.supports(dt)

    def test_memory_roundtrip_and_native_types(self):
        dev = dd.device("numpy")
        samples = {
            dd.float32: ([0.0, -1.5, 3.25], float),
            dd.float64: ([0.0, -1.5, 3.25], float),
            dd.int64: ([-10, 0, 2**40], int),
            dd.bool: ([False, True, False], bool),
        }
        for dt, (vals, py_type) in samples.items():
            z = dev.allocate(4, dt)
            assert isinstance(z, np.ndarray) and z.ndim == 1 and len(z) == 4
            assert dev.download(z) == [py_type(0)] * 4
            buf = dev.upload(vals, dt)
            out = dev.download(buf)
            assert out == vals
            assert all(type(v) is py_type for v in out)
            assert type(dev.read(buf, 1)) is py_type
            assert dev.read(buf, 1) == vals[1]
            dev.write(buf, 2, vals[1])
            assert dev.read(buf, 2) == vals[1]

    def test_upload_write_casts_and_edge_cases(self):
        dev = dd.device("numpy")
        assert dev.download(dev.allocate(0, dd.float32)) == []
        assert dev.download(dev.upload([], dd.int64)) == []
        # Float to int truncates toward zero
        b_int = dev.upload([-2.9, 2.9], dd.int64)
        assert dev.download(b_int) == [-2, 2]
        # Bool truthiness including NaN
        b_bool = dev.upload([0.0, -0.0, 2.5, float("nan")], dd.bool)
        assert dev.download(b_bool) == [False, False, True, True]
        # int64 overflow raises OverflowError (matches PythonDevice)
        with pytest.raises(OverflowError):
            dev.upload([2**63], dd.int64)
        with pytest.raises(OverflowError):
            dev.write(b_int, 0, 2**63)
        # float32 overflow becomes inf
        b_f32 = dev.upload([1e40], dd.float32)
        assert math.isinf(dev.read(b_f32, 0))

    def test_view_positions_matches_strided_positions(self):
        cases = [
            dd.View(None, 3, (), ()),
            dd.View(None, 0, (2, 0, 3), (0, 3, 1)),
            dd.View(None, 0, (4,), (1,)),
            dd.View(None, 2, (2, 3, 4), (12, 4, 1)),
            dd.View(None, 5, (3, 2, 4), (4, 12, 2)),
            dd.View(None, 1, (3, 4), (0, 2)),
            dd.View(None, 4, (2, 1, 3), (9, 0, 3)),
        ]
        for v in cases:
            got = backends._view_positions(v)
            assert isinstance(got, np.ndarray)
            assert got.tolist() == list(dd.strided_positions(v))

    def test_fill_and_copy_and_casts(self):
        rng = random.Random(10)
        dev = dd.device("numpy")
        for shape in [(), (0,), (2, 0, 3), (5,), (3, 4), (2, 3, 4)]:
            for dt in ALL_DTYPES:
                val = True if dt is dd.bool else -7 if dt is dd.int64 else -2.5
                d = dd.full(shape, val, dtype=dt, device=dev)
                t = torch.full(shape, val, dtype=TORCH_DTYPE[dt])
                assert_matches_torch(d, t, f"full {shape} {dt.name}")

        # Strided fill & expanded fill
        d, t = _make_pair(rng, (4, 5), dd.float32, dev)
        d[1::2, ::2].fill_(9.0)
        t[1::2, ::2].fill_(9.0)
        assert_matches_torch(d, t, "strided fill")
        e = dd.zeros((3, 1), dtype=dd.float32, device=dev)
        e.expand(3, 4).fill_(4.5)
        assert e.tolist() == [[4.5], [4.5], [4.5]]

        # Cross-dtype copies (all 16 pairs) on contiguous and strided views
        for src_dt in ALL_DTYPES:
            for dst_dt in ALL_DTYPES:
                d_s, t_s = _make_strided_pair(rng, (2, 3, 4), src_dt, dev)
                assert_matches_torch(d_s.to(dst_dt), t_s.to(TORCH_DTYPE[dst_dt]), f"cast {src_dt}->{dst_dt}")

        # Self-buffer overlapping copy (transpose copy into disjoint slice)
        d, t = _make_pair(rng, (6, 4), dd.float32, dev)
        d[:3].copy_(d[3:])
        t[:3].copy_(t[3:])
        assert_matches_torch(d, t, "same-buffer slice copy")

        # Device transfer python <-> numpy and cat/stack
        dp = dd.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=dd.float32, device="python")
        dn = dp.to("numpy")
        assert dn.device is dev
        assert dn.to("python").tolist() == dp.tolist()
        assert dd.cat([dn, dn], dim=1).tolist() == dd.cat([dp, dp], dim=1).tolist()
        assert dd.stack([dn, dn], dim=0).tolist() == dd.stack([dp, dp], dim=0).tolist()


# =====================================================================================
# Lesson 20: backend-numpy-elementwise
# =====================================================================================


class TestBackendNumpyElementwise:
    lesson = "backend-numpy-elementwise"

    def test_all_unary_ops_and_edges(self):
        rng = random.Random(20)
        dev = dd.device("numpy")
        edge_f = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, float("nan"), float("inf"), float("-inf")]
        for dt in (dd.float32, dd.float64):
            d = dd.tensor(edge_f, dtype=dt, device=dev)
            t = torch.tensor(edge_f, dtype=TORCH_DTYPE[dt])
            assert_matches_torch(-d, -t, f"neg {dt}")
            assert_matches_torch(d.abs(), t.abs(), f"abs {dt}")
            assert_matches_torch(d.exp(), t.exp(), f"exp {dt}")
            assert_matches_torch(d.log(), t.log(), f"log {dt}")
            assert_matches_torch(d.sqrt(), t.sqrt(), f"sqrt {dt}")
            assert_matches_torch(d.tanh(), t.tanh(), f"tanh {dt}")
            assert_matches_torch(d.isnan(), t.isnan(), f"isnan {dt}")
            ds, ts = _make_strided_pair(rng, (2, 3, 4), dt, dev)
            assert_matches_torch(ds.tanh(), ts.tanh(), f"strided tanh {dt}")
            assert_matches_torch((-ds).exp(), (-ts).exp(), f"strided exp {dt}")

        # int64 unary including min int64 wraparound & bitwise_not
        di = dd.tensor([-(2**63), -5, 0, 7, 2**63 - 1], dtype=dd.int64, device=dev)
        ti = torch.tensor([-(2**63), -5, 0, 7, 2**63 - 1], dtype=torch.int64)
        assert_matches_torch(-di, -ti, "int64 neg wrap")
        assert_matches_torch(di.abs(), ti.abs(), "int64 abs wrap")
        assert_matches_torch(~di, ~ti, "int64 bitwise_not")
        # bool logical_not
        db = dd.tensor([True, False, True], dtype=dd.bool, device=dev)
        tb = torch.tensor([True, False, True], dtype=torch.bool)
        assert_matches_torch(~db, ~tb, "bool logical_not")

    def test_all_binary_ops_broadcast_inplace_and_edges(self):
        rng = random.Random(21)
        dev = dd.device("numpy")
        a_edge = [0.0, -0.0, 1.0, -2.0, 2.0, float("nan"), float("inf"), float("-inf")]
        b_edge = [0.0, -0.0, 2.0, 3.0, 0.5, 1.0, -1.0, float("nan")]
        for dt in (dd.float32, dd.float64):
            da = dd.tensor(a_edge, dtype=dt, device=dev)
            db = dd.tensor(b_edge, dtype=dt, device=dev)
            ta = torch.tensor(a_edge, dtype=TORCH_DTYPE[dt])
            tb = torch.tensor(b_edge, dtype=TORCH_DTYPE[dt])
            for name, fn in [
                ("add", lambda x, y: x + y),
                ("sub", lambda x, y: x - y),
                ("mul", lambda x, y: x * y),
                ("div", lambda x, y: x / y),
                ("pow", lambda x, y: x**y),
                ("eq", lambda x, y: x == y),
                ("ne", lambda x, y: x != y),
                ("lt", lambda x, y: x < y),
                ("le", lambda x, y: x <= y),
                ("gt", lambda x, y: x > y),
                ("ge", lambda x, y: x >= y),
            ]:
                assert_matches_torch(fn(da, db), fn(ta, tb), f"{name} {dt}")
            assert_matches_torch(dd.maximum(da, db), torch.maximum(ta, tb), f"maximum {dt}")
            assert_matches_torch(dd.minimum(da, db), torch.minimum(ta, tb), f"minimum {dt}")

        # int64 pow (negative exponents & overflow wrap) and bitwise ops
        ia = [3, -3, 2, 1, -1, -1, 0, 0, 5]
        ib = [45, 45, 63, -5, -3, -4, 0, -1, -2]
        dia = dd.tensor(ia, dtype=dd.int64, device=dev)
        dib = dd.tensor(ib, dtype=dd.int64, device=dev)
        tia = torch.tensor(ia, dtype=torch.int64)
        tib = torch.tensor(ib, dtype=torch.int64)
        assert_matches_torch(dia**dib, tia**tib, "int64 pow")
        assert_matches_torch(dia & dib, tia & tib, "int64 &")
        assert_matches_torch(dia | dib, tia | tib, "int64 |")
        assert_matches_torch(dia ^ dib, tia ^ tib, "int64 ^")
        assert_matches_torch(
            dd.tensor([2**63 - 1], dtype=dd.int64, device=dev) + 1,
            torch.tensor([2**63 - 1], dtype=torch.int64) + 1,
            "int64 add wrap",
        )

        # bool logical ops
        ba = dd.tensor([True, True, False, False], dtype=dd.bool, device=dev)
        bb = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
        tba = torch.tensor([True, True, False, False], dtype=torch.bool)
        tbb = torch.tensor([True, False, True, False], dtype=torch.bool)
        assert_matches_torch(ba & bb, tba & tbb, "bool &")
        assert_matches_torch(ba | bb, tba | tbb, "bool |")
        assert_matches_torch(ba ^ bb, tba ^ tbb, "bool ^")

        # Broadcast strided + in-place aliasing
        da, ta = _make_strided_pair(rng, (2, 3, 4), dd.float32, dev)
        db, tb = _make_strided_pair(rng, (1, 4), dd.float32, dev)
        assert_matches_torch(da + db, ta + tb, "broadcast strided add")
        dc, tc = _make_pair(rng, (3, 4), dd.float32, dev)
        dc.add_(dc)
        tc.add_(tc)
        assert_matches_torch(dc, tc, "inplace self add_")

    def test_where_strided_and_broadcast(self):
        rng = random.Random(22)
        dev = dd.device("numpy")
        for dt in ALL_DTYPES:
            c, tc = _make_strided_pair(rng, (2, 1, 4), dd.bool, dev)
            a, ta = _make_strided_pair(rng, (1, 3, 4), dt, dev)
            b, tb = _make_strided_pair(rng, (2, 3, 1), dt, dev)
            assert_matches_torch(dd.where(c, a, b), torch.where(tc, ta, tb), f"where {dt}")
        # 0-d and empty
        c0 = dd.tensor(True, dtype=dd.bool, device=dev)
        assert dd.where(c0, 3.0, 4.0).item() == 3.0
        ce = dd.zeros((2, 0), dtype=dd.bool, device=dev)
        ae = dd.zeros((2, 0), dtype=dd.float32, device=dev)
        assert dd.where(ce, ae, ae).shape == (2, 0)


# =====================================================================================
# Lesson 30: backend-numpy-reduce-matmul
# =====================================================================================


class TestBackendNumpyReduceMatmul:
    lesson = "backend-numpy-reduce-matmul"

    def test_reduce_all_ops_dims_and_edge_cases(self):
        rng = random.Random(30)
        dev = dd.device("numpy")
        for dt in (dd.float32, dd.float64, dd.int64):
            d, t = _make_strided_pair(rng, (2, 3, 4), dt, dev)
            for dim in (None, 0, 1, -1, (0, 2)):
                for keepdim in (False, True):
                    if dim is None and keepdim:
                        continue
                    kw = {} if dim is None else {"dim": dim, "keepdim": keepdim}
                    assert_matches_torch(d.sum(**kw), t.sum(**kw), f"sum {dt} {dim} {keepdim}")
                    assert_matches_torch(d.amax(**kw), t.amax(**kw), f"amax {dt} {dim} {keepdim}")
                    assert_matches_torch(d.amin(**kw), t.amin(**kw), f"amin {dt} {dim} {keepdim}")
                    if dt.is_floating_point:
                        assert_matches_torch(d.mean(**kw), t.mean(**kw), f"mean {dt} {dim} {keepdim}")
            assert_matches_torch(d.prod(), t.prod(), f"prod all {dt}")
            assert_matches_torch(d.prod(dim=1, keepdim=True), t.prod(dim=1, keepdim=True), f"prod dim=1 {dt}")
            assert_matches_torch(d.argmax(dim=2), t.argmax(dim=2), f"argmax {dt}")
            assert_matches_torch(d.argmin(dim=1), t.argmin(dim=1), f"argmin {dt}")
            mv_d = d.max(dim=1)
            mv_t = t.max(dim=1)
            assert_matches_torch(mv_d.values, mv_t.values, f"max values {dt}")
            assert_matches_torch(mv_d.indices, mv_t.indices, f"max indices {dt}")

        # Bool reductions
        db, tb = _make_strided_pair(rng, (2, 3, 4), dd.bool, dev)
        for dim in (None, 0, 1, (0, 2)):
            assert_matches_torch(db.all(dim=dim), tb.all(dim=dim), f"all {dim}")
            assert_matches_torch(db.any(dim=dim), tb.any(dim=dim), f"any {dim}")
            assert_matches_torch(db.sum(dim=dim), tb.sum(dim=dim), f"bool sum {dim}")

        # NaN propagation in amax/amin/argmax
        dn = dd.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -2.0]], dtype=dd.float32, device=dev)
        tn = torch.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -2.0]], dtype=torch.float32)
        assert_matches_torch(dn.amax(dim=1), tn.amax(dim=1), "amax nan")
        assert_matches_torch(dn.amin(dim=1), tn.amin(dim=1), "amin nan")
        assert_matches_torch(dn.argmax(dim=1), tn.argmax(dim=1), "argmax nan/tie")

        # 0-d and empty reductions
        d0 = dd.tensor(5.0, dtype=dd.float32, device=dev)
        assert d0.sum().item() == 5.0
        de = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
        assert_matches_torch(de.sum(dim=1), torch.zeros((2, 0, 3)).sum(dim=1), "empty sum")

    def test_matmul_shapes_dtypes_and_strides(self):
        rng = random.Random(31)
        dev = dd.device("numpy")
        shape_pairs = [
            ((5,), (5,)),
            ((3, 4), (4, 5)),
            ((4,), (4, 5)),
            ((3, 4), (4,)),
            ((2, 3, 4), (2, 4, 5)),
            ((2, 1, 3, 4), (1, 5, 4, 2)),
            ((2, 3, 0), (2, 0, 4)),
            ((0, 3, 4), (0, 4, 5)),
        ]
        for dt in (dd.float32, dd.float64, dd.int64):
            for sa, sb in shape_pairs:
                da, ta = _make_strided_pair(rng, sa, dt, dev) if 0 not in sa else _make_pair(rng, sa, dt, dev)
                db, tb = _make_strided_pair(rng, sb, dt, dev) if 0 not in sb else _make_pair(rng, sb, dt, dev)
                assert_matches_torch(da @ db, ta @ tb, f"matmul {sa}@{sb} {dt}")


# =====================================================================================
# Lesson 40: backend-numpy-positions
# =====================================================================================


class TestBackendNumpyPositions:
    lesson = "backend-numpy-positions"

    def test_take_put_put_add_and_indexing(self):
        rng = random.Random(40)
        dev = dd.device("numpy")
        for dt in ALL_DTYPES:
            d, t = _make_strided_pair(rng, (4, 5, 3), dt, dev)
            idx0 = dd.tensor([[0, 2], [3, 1]], dtype=dd.int64, device=dev)
            idx1 = dd.tensor([4, 1], dtype=dd.int64, device=dev)
            tidx0 = torch.tensor([[0, 2], [3, 1]], dtype=torch.int64)
            tidx1 = torch.tensor([4, 1], dtype=torch.int64)
            assert_matches_torch(d[idx0, idx1], t[tidx0, tidx1], f"advanced index {dt}")
            assert_matches_torch(d.index_select(1, idx1), t.index_select(1, tidx1), f"index_select {dt}")

            g_idx = dd.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=dd.int64, device=dev)
            tg_idx = torch.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=torch.int64)
            assert_matches_torch(d[:2, :2].gather(2, g_idx), t[:2, :2].gather(2, tg_idx), f"gather {dt}")

            # Mask indexing and nonzero
            mask, tmask = _make_pair(rng, (4, 5), dd.bool, dev)
            assert_matches_torch(d[mask], t[tmask], f"mask index {dt}")
            assert_matches_torch(mask.nonzero(), tmask.nonzero(), "nonzero")

            # put (unique indices) and put_add (repeated indices!)
            base_d, base_t = _make_pair(rng, (5, 3), dt, dev)
            rep_idx = dd.tensor([0, 2, 0, 2, 0], dtype=dd.int64, device=dev)
            trep_idx = torch.tensor([0, 2, 0, 2, 0], dtype=torch.int64)
            src_d, src_t = _make_pair(rng, (5, 3), dt, dev)
            base_d.index_add_(0, rep_idx, src_d)
            base_t.index_add_(0, trep_idx, src_t)
            assert_matches_torch(base_d, base_t, f"index_add_ repeated {dt}")

            u_idx = dd.tensor([3, 1, 4], dtype=dd.int64, device=dev)
            tu_idx = torch.tensor([3, 1, 4], dtype=torch.int64)
            put_src, tput_src = _make_pair(rng, (3, 3), dt, dev)
            base_d[u_idx] = put_src
            base_t[tu_idx] = tput_src
            assert_matches_torch(base_d, base_t, f"setitem tensor {dt}")

            # scatter_add_ with repeated targets
            sc_d = dd.zeros((3, 4), dtype=dt, device=dev)
            sc_t = torch.zeros((3, 4), dtype=TORCH_DTYPE[dt])
            s_idx = dd.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=dd.int64, device=dev)
            ts_idx = torch.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=torch.int64)
            sv_d, sv_t = _make_pair(rng, (3, 3), dt, dev)
            sc_d.scatter_add_(1, s_idx, sv_d)
            sc_t.scatter_add_(1, ts_idx, sv_t)
            assert_matches_torch(sc_d, sc_t, f"scatter_add_ {dt}")

        # Bool put_add is logical OR
        b_dst = dd.tensor([False, False, True], dtype=dd.bool, device=dev)
        b_idx = dd.tensor([0, 0, 1], dtype=dd.int64, device=dev)
        b_src = dd.tensor([False, True, False], dtype=dd.bool, device=dev)
        b_dst.index_put_((b_idx,), b_src, accumulate=True)
        assert b_dst.tolist() == [True, False, True]

        # int64 put_add overflow wraps
        i_dst = dd.tensor([2**63 - 1, 0], dtype=dd.int64, device=dev)
        i_idx = dd.tensor([0, 0], dtype=dd.int64, device=dev)
        i_src = dd.tensor([1, 2], dtype=dd.int64, device=dev)
        i_dst.index_put_((i_idx,), i_src, accumulate=True)
        assert i_dst.tolist() == [-(2**63) + 2, 0]

    def test_dyad_rnn_conformance_python_vs_numpy(self):
        rng_p = random.Random(99)
        rng_n = random.Random(99)
        V, D, H, B, T = 10, 6, 8, 3, 5
        for dt in (dd.float32, dd.float64):
            params_p = [
                dd.randn(V, D, generator=rng_p, dtype=dt, device="python"),
                dd.randn(D, H, generator=rng_p, dtype=dt, device="python"),
                dd.randn(H, H, generator=rng_p, dtype=dt, device="python"),
                dd.randn(H, generator=rng_p, dtype=dt, device="python"),
                dd.randn(H, V, generator=rng_p, dtype=dt, device="python"),
                dd.randn(V, generator=rng_p, dtype=dt, device="python"),
            ]
            params_n = [
                dd.randn(V, D, generator=rng_n, dtype=dt, device="numpy"),
                dd.randn(D, H, generator=rng_n, dtype=dt, device="numpy"),
                dd.randn(H, H, generator=rng_n, dtype=dt, device="numpy"),
                dd.randn(H, generator=rng_n, dtype=dt, device="numpy"),
                dd.randn(H, V, generator=rng_n, dtype=dt, device="numpy"),
                dd.randn(V, generator=rng_n, dtype=dt, device="numpy"),
            ]
            toks = [[(b + t) % V for t in range(T)] for b in range(B)]
            tgts = [[(b + t + 1) % V for t in range(T)] for b in range(B)]
            h0_p = dd.zeros((B, H), dtype=dt, device="python")
            h0_n = dd.zeros((B, H), dtype=dt, device="numpy")
            loss_p = dd.rnn_language_model_loss(
                *params_p,
                dd.tensor(toks, dtype=dd.int64, device="python"),
                dd.tensor(tgts, dtype=dd.int64, device="python"),
                h0_p,
            )
            loss_n = dd.rnn_language_model_loss(
                *params_n,
                dd.tensor(toks, dtype=dd.int64, device="numpy"),
                dd.tensor(tgts, dtype=dd.int64, device="numpy"),
                h0_n,
            )
            assert_matches_dyad(loss_n, loss_p, f"rnn loss {dt}")


# =====================================================================================
# Lesson 50: backend-fast-paths
# =====================================================================================


class TestBackendFastPaths:
    lesson = "backend-fast-paths"

    def test_is_contiguous_and_coalesce_and_as_numpy_view(self):
        assert isinstance(dd.device("numpy"), backends.FastNumpyDevice)
        assert backends.is_contiguous(dd.View(None, 0, (2, 3, 4), (12, 4, 1)))
        assert backends.is_contiguous(dd.View(None, 7, (2, 1, 4), (4, 99, 1)))
        assert backends.is_contiguous(dd.View(None, 0, (2, 0, 4), (99, 99, 99)))
        assert backends.is_contiguous(dd.View(None, 3, (), ()))
        assert not backends.is_contiguous(dd.View(None, 0, (3, 2, 4), (4, 12, 1)))
        assert not backends.is_contiguous(dd.View(None, 0, (4,), (2,)))
        assert not backends.is_contiguous(dd.View(None, 0, (2, 3), (0, 1)))

        # Coalescing contiguous views merges to 1-D
        va = dd.View(None, 0, (2, 3, 4), (12, 4, 1))
        vb = dd.View(None, 5, (2, 3, 4), (12, 4, 1))
        ca, cb = backends.coalesce_axes((va, vb))
        assert ca.shape == (24,) and ca.strides == (1,) and cb.strides == (1,) and cb.offset == 5

        # Coalescing with broadcast merges outer (2, 3) -> (6,), preserves (4,)
        vc = dd.View(None, 0, (2, 3, 4), (0, 0, 1))
        ca, cc = backends.coalesce_axes((va, vc))
        assert ca.shape == (6, 4) and ca.strides == (4, 1) and cc.strides == (0, 1)

        # Zero-copy numpy view shares memory
        buf = np.arange(24, dtype=np.float32)
        v = dd.View(buf, 2, (2, 3), (6, 2))
        arr = backends.as_numpy_view(v)
        assert np.shares_memory(arr, buf)
        assert arr.tolist() == [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]

    def test_fast_parity_with_plain_numpy_on_tricky_layouts(self):
        rng = random.Random(50)
        plain = backends.NumpyDevice()
        fast = backends.FastNumpyDevice()

        # Overlapping unfold window copy / unary / reduce fallback
        dp = dd.arange(10, dtype=dd.float32, device=plain).unfold(0, 4, 2)
        df = dd.arange(10, dtype=dd.float32, device=fast).unfold(0, 4, 2)
        assert_matches_dyad(df.clone(), dp.clone(), "unfold clone")
        assert_matches_dyad(df * 2.0 + 1.0, dp * 2.0 + 1.0, "unfold arith")
        assert_matches_dyad(df.sum(dim=1), dp.sum(dim=1), "unfold reduce")

        # Self-buffer slice copy + direct overlapping copy kernel safety
        ap, _ = _make_pair(rng, (10,), dd.float32, plain)
        af = ap.to(fast)
        ap[5:].copy_(ap[:5])
        af[5:].copy_(af[:5])
        assert_matches_dyad(af, ap, "same-buffer slice copy")
        plain.copy(ap[1:6]._operand(), ap[0:5]._operand())
        fast.copy(af[1:6]._operand(), af[0:5]._operand())
        assert_matches_dyad(af, ap, "direct overlapping 1D self copy")

        # Strided reductions, matmul, where
        xp, _ = _make_strided_pair(rng, (2, 3, 4), dd.float32, plain)
        xf = dd.tensor(xp.tolist(), dtype=dd.float32, device=fast)
        assert_matches_dyad(xf.sum(dim=(0, 2)), xp.sum(dim=(0, 2)), "fast multi-dim sum")
        assert_matches_dyad(xf.amax(dim=1), xp.amax(dim=1), "fast amax")
        yp, _ = _make_strided_pair(rng, (2, 4, 5), dd.float32, plain)
        yf = dd.tensor(yp.tolist(), dtype=dd.float32, device=fast)
        assert_matches_dyad(xf @ yf, xp @ yp, "fast batched matmul")

    def test_fast_paths_measurable_speedup(self):
        plain = backends.NumpyDevice()
        fast = backends.FastNumpyDevice()
        rng = random.Random(51)
        ap = dd.randn(256, 256, generator=rng, device=plain)
        bp = dd.randn(256, 256, generator=rng, device=plain)
        af = ap.to(fast)
        bf = bp.to(fast)

        def measure(fn, repeats=30):
            fn()
            t0 = time.perf_counter()
            for _ in range(repeats):
                fn()
            return (time.perf_counter() - t0) / repeats

        t_add_plain = measure(lambda: ap + bp)
        t_add_fast = measure(lambda: af + bf)
        assert t_add_plain / t_add_fast >= 3.0, (
            f"expected >=3x speedup on (256,256) add, got {t_add_plain / t_add_fast:.2f}x"
        )

        t_sum_plain = measure(lambda: ap.sum(dim=1))
        t_sum_fast = measure(lambda: af.sum(dim=1))
        assert t_sum_plain / t_sum_fast >= 3.0, (
            f"expected >=3x speedup on (256,256) sum, got {t_sum_plain / t_sum_fast:.2f}x"
        )

        t_copy_plain = measure(lambda: ap.clone())
        t_copy_fast = measure(lambda: af.clone())
        assert t_copy_plain / t_copy_fast >= 3.0, (
            f"expected >=3x speedup on (256,256) copy, got {t_copy_plain / t_copy_fast:.2f}x"
        )


# =====================================================================================
# Lesson 60: backend-webgpu-memory
# =====================================================================================


class TestBackendWebGPUMemory:
    lesson = "backend-webgpu-memory"

    def test_device_registration_and_dtypes(self):
        dev = dd.device("webgpu")
        assert isinstance(dev, backends.WebGPUDevice)
        assert dev.name == "webgpu"
        assert dev.supports(dd.float32)
        assert dev.supports(dd.int64)
        assert dev.supports(dd.bool)
        assert not dev.supports(dd.float64)
        with pytest.raises(TypeError):
            dd.zeros(4, dtype=dd.float64, device="webgpu")

    def test_gpu_buffers_roundtrip_and_readback_counter(self):
        _require_webgpu()
        dev = dd.device("webgpu")
        dev.reset_stats()
        samples = {
            dd.float32: ([0.0, -1.5, 3.25], float),
            dd.int64: ([-10, 0, 42], int),
            dd.bool: ([False, True, False], bool),
        }
        for dt, (vals, py_type) in samples.items():
            z = dev.allocate(4, dt)
            assert isinstance(z, backends.WebGPUBuffer) and z.size == 4 and z.dtype is dt
            assert dev.readbacks == 0
            assert dev.download(z) == [py_type(0)] * 4
            assert dev.readbacks == 1
            buf = dev.upload(vals, dt)
            out = dev.download(buf)
            assert out == vals and all(type(v) is py_type for v in out)
            assert type(dev.read(buf, 1)) is py_type and dev.read(buf, 1) == vals[1]
            rb_before = dev.readbacks
            dev.write(buf, 2, vals[1])
            assert dev.readbacks == rb_before
            assert dev.read(buf, 2) == vals[1]
            dev.reset_stats()

        # Empty buffer allocates cleanly and downloads [] with 0 readbacks
        empty = dev.allocate(0, dd.float32)
        assert empty.size == 0 and dev.download(empty) == [] and dev.readbacks == 0
        # int32 overflow raises OverflowError; float32 overflow becomes inf
        with pytest.raises(OverflowError):
            dev.upload([2**31], dd.int64)
        b_inf = dev.upload([1e40], dd.float32)
        assert math.isinf(dev.read(b_inf, 0))


# =====================================================================================
# Lesson 70: backend-webgpu-binary
# =====================================================================================


class TestBackendWebGPUBinary:
    lesson = "backend-webgpu-binary"

    def test_pack_strided_meta_limits_and_0d(self):
        v0 = dd.View(None, 5, (), ())
        packed = backends._pack_strided_meta((), (v0,))
        words = list(np.frombuffer(packed, dtype="<u4"))
        assert words[0] == 1 and words[1] == 1 and words[2] == 5
        assert words[3] == 1 and words[11] == 0
        with pytest.raises(ValueError):
            backends._pack_strided_meta((1,) * 9, (dd.View(None, 0, (1,) * 9, (1,) * 9),))

    def test_binary_all_ops_broadcast_strided_and_aliasing(self):
        _require_webgpu()
        rng = random.Random(70)
        dev = dd.device("webgpu")

        # Float32 edge cases
        a_edge = [0.0, -0.0, 1.0, -2.0, 2.0, float("nan"), float("inf"), float("-inf")]
        b_edge = [0.0, -0.0, 2.0, 3.0, 0.5, 1.0, -1.0, float("nan")]
        da = dd.tensor(a_edge, dtype=dd.float32, device=dev)
        db = dd.tensor(b_edge, dtype=dd.float32, device=dev)
        ta = torch.tensor(a_edge, dtype=torch.float32)
        tb = torch.tensor(b_edge, dtype=torch.float32)
        for name, fn in [
            ("add", lambda x, y: x + y),
            ("sub", lambda x, y: x - y),
            ("mul", lambda x, y: x * y),
            ("div", lambda x, y: x / y),
            ("pow", lambda x, y: x**y),
            ("eq", lambda x, y: x == y),
            ("ne", lambda x, y: x != y),
            ("lt", lambda x, y: x < y),
            ("le", lambda x, y: x <= y),
            ("gt", lambda x, y: x > y),
            ("ge", lambda x, y: x >= y),
        ]:
            assert_matches_torch(fn(da, db), fn(ta, tb), f"webgpu {name}")
        assert_matches_torch(dd.maximum(da, db), torch.maximum(ta, tb), "webgpu maximum")
        assert_matches_torch(dd.minimum(da, db), torch.minimum(ta, tb), "webgpu minimum")
        # IEEE-754 / PyTorch parity: 1.0 ** NaN == 1.0 and NaN ** 0.0 == 1.0
        dp_a = dd.tensor([1.0, float("nan")], dtype=dd.float32, device=dev)
        dp_b = dd.tensor([float("nan"), 0.0], dtype=dd.float32, device=dev)
        tp_a = torch.tensor([1.0, float("nan")], dtype=torch.float32)
        tp_b = torch.tensor([float("nan"), 0.0], dtype=torch.float32)
        assert_matches_torch(dp_a**dp_b, tp_a**tp_b, "webgpu pow 1**nan and nan**0")

        # Int64 arithmetic, pow, bitwise
        dia = dd.tensor([-3, -1, 0, 1, 2, 7], dtype=dd.int64, device=dev)
        dib = dd.tensor([-2, -3, 0, 3, 4, 2], dtype=dd.int64, device=dev)
        tia = torch.tensor([-3, -1, 0, 1, 2, 7], dtype=torch.int64)
        tib = torch.tensor([-2, -3, 0, 3, 4, 2], dtype=torch.int64)
        assert_matches_torch(dia**dib, tia**tib, "webgpu int pow")
        assert_matches_torch(dia & dib, tia & tib, "webgpu bit and")
        assert_matches_torch(dia | dib, tia | tib, "webgpu bit or")
        assert_matches_torch(dia ^ dib, tia ^ tib, "webgpu bit xor")

        # Bool logical ops
        ba = dd.tensor([True, True, False, False], dtype=dd.bool, device=dev)
        bb = dd.tensor([True, False, True, False], dtype=dd.bool, device=dev)
        assert (ba & bb).tolist() == [True, False, False, False]
        assert (ba | bb).tolist() == [True, True, True, False]
        assert (ba ^ bb).tolist() == [False, True, True, False]

        # Strided broadcast + in-place buffer aliasing (same GPUBuffer as read & write!)
        sx, tsx = _make_strided_pair(rng, (2, 3, 4), dd.float32, dev)
        sy, tsy = _make_strided_pair(rng, (1, 4), dd.float32, dev)
        assert_matches_torch(sx + sy, tsx + tsy, "webgpu strided broadcast add")

        ax, tax = _make_pair(rng, (4, 5), dd.float32, dev)
        ax.add_(ax)
        tax.add_(tax)
        assert_matches_torch(ax, tax, "webgpu inplace self add_")
        ax[::2].mul_(ax[1::2])
        tax[::2].mul_(tax[1::2])
        assert_matches_torch(ax, tax, "webgpu strided alias mul_")

        # Pipeline cache reuse
        _ = ax + ax
        cached = len(dev._pipelines)
        dev.reset_stats()
        for _ in range(5):
            _ = ax + ax
        assert len(dev._pipelines) == cached
        assert dev.dispatches == 5
        assert dev.readbacks == 0


# =====================================================================================
# Lesson 80: backend-webgpu-templates
# =====================================================================================


class TestBackendWebGPUTemplates:
    lesson = "backend-webgpu-templates"

    def test_fill_copy_unary_where_on_gpu(self):
        _require_webgpu()
        rng = random.Random(80)
        dev = dd.device("webgpu")

        # Fill contiguous, strided, expanded, 0-d, empty
        d, t = _make_pair(rng, (4, 5), dd.float32, dev)
        d[1::2, ::2].fill_(-3.5)
        t[1::2, ::2].fill_(-3.5)
        assert_matches_torch(d, t, "webgpu strided fill")
        e = dd.zeros((3, 1), dtype=dd.int64, device=dev)
        e.expand(3, 4).fill_(9)
        assert e.tolist() == [[9], [9], [9]]

        # Cross-dtype copy (all 9 pairs) + self-buffer slice copy
        for src_dt in GPU_DTYPES:
            for dst_dt in GPU_DTYPES:
                ds, ts = _make_strided_pair(rng, (2, 3, 4), src_dt, dev)
                assert_matches_torch(ds.to(dst_dt), ts.to(TORCH_DTYPE[dst_dt]), f"webgpu cast {src_dt}->{dst_dt}")
        # NaN to bool must be True
        assert dd.tensor([0.0, float("nan")], dtype=dd.float32, device=dev).to(dd.bool).tolist() == [False, True]
        # Self-buffer slice copy + direct overlapping copy kernel safety
        sc, tsc = _make_pair(rng, (10,), dd.float32, dev)
        sc[5:].copy_(sc[:5])
        tsc[5:].copy_(tsc[:5])
        assert_matches_torch(sc, tsc, "webgpu same-buffer slice copy")
        expected_overlap = sc.tolist()
        expected_overlap[1:6] = expected_overlap[0:5]
        dev.copy(sc[1:6]._operand(), sc[0:5]._operand())
        assert sc.tolist() == expected_overlap

        # All 9 unary ops with IEEE edge values
        edge_f = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, float("nan"), float("inf"), float("-inf")]
        df = dd.tensor(edge_f, dtype=dd.float32, device=dev)
        tf = torch.tensor(edge_f, dtype=torch.float32)
        assert_matches_torch(-df, -tf, "webgpu neg")
        assert_matches_torch(df.abs(), tf.abs(), "webgpu abs")
        assert_matches_torch(df.exp(), tf.exp(), "webgpu exp")
        assert_matches_torch(df.log(), tf.log(), "webgpu log")
        assert_matches_torch(df.sqrt(), tf.sqrt(), "webgpu sqrt")
        assert_matches_torch(df.tanh(), tf.tanh(), "webgpu tanh")
        assert_matches_torch(df.isnan(), tf.isnan(), "webgpu isnan")
        di = dd.tensor([-5, 0, 7], dtype=dd.int64, device=dev)
        assert (~di).tolist() == [4, -1, -8]
        db = dd.tensor([True, False], dtype=dd.bool, device=dev)
        assert (~db).tolist() == [False, True]

        # Where across all 3 dtypes with strided broadcast
        for dt in GPU_DTYPES:
            c, tc = _make_strided_pair(rng, (2, 1, 4), dd.bool, dev)
            a, ta = _make_strided_pair(rng, (1, 3, 4), dt, dev)
            b, tb = _make_strided_pair(rng, (2, 3, 1), dt, dev)
            assert_matches_torch(dd.where(c, a, b), torch.where(tc, ta, tb), f"webgpu where {dt}")

        # Verify pure GPU compute makes 0 CPU readbacks
        dev.reset_stats()
        x = dd.full((3, 4), 2.0, dtype=dd.float32, device=dev)
        y = (x.tanh() + x.exp()).abs()
        assert dev.readbacks == 0 and dev.dispatches >= 4
        assert y.shape == (3, 4)


# =====================================================================================
# Lesson 90: backend-webgpu-reduce-matmul
# =====================================================================================


class TestBackendWebGPUReduceMatmul:
    lesson = "backend-webgpu-reduce-matmul"

    def test_reduce_all_ops_on_gpu(self):
        _require_webgpu()
        rng = random.Random(90)
        dev = dd.device("webgpu")
        for dt in (dd.float32, dd.int64):
            d, t = _make_strided_pair(rng, (2, 3, 4), dt, dev)
            for dim in (None, 0, 1, -1, (0, 2)):
                for keepdim in (False, True):
                    if dim is None and keepdim:
                        continue
                    kw = {} if dim is None else {"dim": dim, "keepdim": keepdim}
                    assert_matches_torch(d.sum(**kw), t.sum(**kw), f"gpu sum {dt} {dim} {keepdim}")
                    assert_matches_torch(d.amax(**kw), t.amax(**kw), f"gpu amax {dt} {dim} {keepdim}")
                    assert_matches_torch(d.amin(**kw), t.amin(**kw), f"gpu amin {dt} {dim} {keepdim}")
                    if dt.is_floating_point:
                        assert_matches_torch(d.mean(**kw), t.mean(**kw), f"gpu mean {dt} {dim} {keepdim}")
            assert_matches_torch(d.prod(dim=1), t.prod(dim=1), f"gpu prod {dt}")
            assert_matches_torch(d.argmax(dim=2), t.argmax(dim=2), f"gpu argmax {dt}")
            assert_matches_torch(d.argmin(dim=0), t.argmin(dim=0), f"gpu argmin {dt}")

        # Bool reductions
        db, tb = _make_strided_pair(rng, (2, 3, 4), dd.bool, dev)
        assert_matches_torch(db.all(dim=1), tb.all(dim=1), "gpu all")
        assert_matches_torch(db.any(dim=(0, 2)), tb.any(dim=(0, 2)), "gpu any")
        assert_matches_torch(db.all(), tb.all(), "gpu all scalar")
        assert_matches_torch(db.any(), tb.any(), "gpu any scalar")

        # NaN propagation & 0-d
        dn = dd.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -1.0]], dtype=dd.float32, device=dev)
        tn = torch.tensor([[1.0, float("nan"), 3.0], [-5.0, -2.0, -1.0]], dtype=torch.float32)
        assert_matches_torch(dn.amax(dim=1), tn.amax(dim=1), "gpu amax nan")
        assert_matches_torch(dn.amin(dim=1), tn.amin(dim=1), "gpu amin nan")
        assert_matches_torch(dn.argmax(dim=1), tn.argmax(dim=1), "gpu argmax nan")
        assert dd.tensor(7.0, dtype=dd.float32, device=dev).sum().item() == 7.0

    def test_matmul_on_gpu(self):
        _require_webgpu()
        rng = random.Random(91)
        dev = dd.device("webgpu")
        shape_pairs = [
            ((5,), (5,)),
            ((3, 4), (4, 5)),
            ((4,), (4, 5)),
            ((3, 4), (4,)),
            ((2, 3, 4), (2, 4, 5)),
            ((2, 1, 3, 4), (1, 5, 4, 2)),
            ((2, 3, 0), (2, 0, 4)),
            ((0, 3, 4), (0, 4, 5)),
        ]
        for dt in (dd.float32, dd.int64):
            for sa, sb in shape_pairs:
                da, ta = _make_strided_pair(rng, sa, dt, dev) if 0 not in sa else _make_pair(rng, sa, dt, dev)
                db, tb = _make_strided_pair(rng, sb, dt, dev) if 0 not in sb else _make_pair(rng, sb, dt, dev)
                assert_matches_torch(da @ db, ta @ tb, f"gpu matmul {sa}@{sb} {dt}")


# =====================================================================================
# Lesson 100: backend-webgpu-training
# =====================================================================================


class TestBackendWebGPUTraining:
    lesson = "backend-webgpu-training"

    def test_take_put_and_atomic_put_add_stress(self):
        _require_webgpu()
        rng = random.Random(100)
        dev = dd.device("webgpu")

        # High-contention atomic put_add stress test: 2048 threads colliding into 4 slots!
        n = 2048
        idx = dd.tensor([i % 4 for i in range(n)], dtype=dd.int64, device=dev)
        # float32 CAS
        f_dst = dd.zeros(4, dtype=dd.float32, device=dev)
        f_src = dd.full((n,), 0.25, dtype=dd.float32, device=dev)
        f_dst.index_put_((idx,), f_src, accumulate=True)
        assert f_dst.tolist() == [128.0, 128.0, 128.0, 128.0]
        # int64 atomicAdd
        i_dst = dd.zeros(4, dtype=dd.int64, device=dev)
        i_src = dd.full((n,), 3, dtype=dd.int64, device=dev)
        i_dst.index_put_((idx,), i_src, accumulate=True)
        assert i_dst.tolist() == [1536, 1536, 1536, 1536]
        # bool atomicOr
        b_dst = dd.zeros(4, dtype=dd.bool, device=dev)
        b_src = dd.tensor([i == 5 or i == 1002 for i in range(n)], dtype=dd.bool, device=dev)
        b_dst.index_put_((idx,), b_src, accumulate=True)
        assert b_dst.tolist() == [False, True, True, False]

        # gather, index_select, scatter_, scatter_add_, index_add_, mask indexing
        for dt in GPU_DTYPES:
            d, t = _make_strided_pair(rng, (4, 5, 3), dt, dev)
            idx1 = dd.tensor([3, 0, 3], dtype=dd.int64, device=dev)
            tidx1 = torch.tensor([3, 0, 3], dtype=torch.int64)
            assert_matches_torch(d.index_select(1, idx1), t.index_select(1, tidx1), f"gpu index_select {dt}")
            g_idx = dd.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=dd.int64, device=dev)
            tg_idx = torch.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=torch.int64)
            assert_matches_torch(d[:2, :2].gather(2, g_idx), t[:2, :2].gather(2, tg_idx), f"gpu gather {dt}")

            sc_d = dd.zeros((3, 4), dtype=dt, device=dev)
            sc_t = torch.zeros((3, 4), dtype=TORCH_DTYPE[dt])
            s_idx = dd.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=dd.int64, device=dev)
            ts_idx = torch.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=torch.int64)
            sv_d, sv_t = _make_pair(rng, (3, 3), dt, dev)
            sc_d.scatter_add_(1, s_idx, sv_d)
            sc_t.scatter_add_(1, ts_idx, sv_t)
            assert_matches_torch(sc_d, sc_t, f"gpu scatter_add_ {dt}")

            u_idx = dd.tensor([2, 0], dtype=dd.int64, device=dev)
            tu_idx = torch.tensor([2, 0], dtype=torch.int64)
            pv_d, pv_t = _make_pair(rng, (2, 4), dt, dev)
            sc_d[u_idx] = pv_d
            sc_t[tu_idx] = pv_t
            assert_matches_torch(sc_d, sc_t, f"gpu put {dt}")

        # Observe readbacks caused by dyad's index bounds check (2 readbacks per index tensor)
        table = dd.zeros((8, 4), dtype=dd.float32, device=dev)
        tok = dd.tensor([1, 3, 5], dtype=dd.int64, device=dev)
        dev.reset_stats()
        _ = table[tok]
        assert dev.readbacks == 2

    def test_unmodified_nabla_rnn_trains_on_webgpu(self):
        _require_webgpu()
        seq = [0, 1, 2, 3, 4, 5, 6, 7]
        _, np_losses = backends.train_rnn_on_device(
            seq, vocab_size=8, embed_dim=6, hidden_dim=12, steps=20, lr=0.08, seed=42, device="numpy"
        )
        dev = dd.device("webgpu")
        dev.reset_stats()
        model, gpu_losses = backends.train_rnn_on_device(
            seq, vocab_size=8, embed_dim=6, hidden_dim=12, steps=20, lr=0.08, seed=42, device="webgpu"
        )
        assert all(p.device is dev for p in model.parameters())
        assert gpu_losses[0] > 1.8
        assert gpu_losses[-1] < 0.05
        assert dev.dispatches > 100
        assert dev.readbacks > 0
        for step, (nl, gl) in enumerate(zip(np_losses, gpu_losses)):
            assert abs(nl - gl) < 1e-4, f"step {step}: numpy={nl} vs webgpu={gl}"

    def test_unmodified_nabla_gru_trains_on_webgpu(self):
        _require_webgpu()
        import nabla as nb

        dev = dd.device("webgpu")
        seq = [0, 1, 2, 3, 4, 5]
        tokens = dd.tensor([seq[:-1]], dtype=dd.int64, device=dev)
        targets = dd.tensor([seq[1:]], dtype=dd.int64, device=dev)
        _, losses = nb.train_gated_lm(
            "gru",
            vocab_size=6,
            embed_dim=6,
            hidden_dim=10,
            tokens=tokens,
            targets=targets,
            steps=10,
            lr=0.08,
            generator=random.Random(7),
            dtype=dd.float32,
            device=dev,
        )
        assert losses[-1] < losses[0] * 0.4
