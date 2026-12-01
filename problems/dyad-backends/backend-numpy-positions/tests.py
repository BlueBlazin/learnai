"""Tests for backend-numpy-positions, a lesson of the chain `backends`."""

import math
import random

import torch

import dyad as dd
from learnai.judge import case, check

TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.float64: torch.float64,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}
ALL_DTYPES = (dd.float32, dd.float64, dd.int64, dd.bool)


def _close(a, b, tol):
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(_close(x, y, tol) for x, y in zip(a, b))
        )
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def _check_tensor(d, t, what, rule=None, tol=None):
    check.equal(d.shape, tuple(t.shape), label=f"{what} shape")
    check.equal(TORCH_DTYPE[d.dtype], t.dtype, label=f"{what} dtype")
    if tol is None:
        tol = 0.0 if d.dtype.category < 2 else (1e-5 if d.dtype is dd.float32 else 1e-12)
    dv, tv = d.tolist(), t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(dv, tv, tol),
        f"{what}: values do not match PyTorch{suffix}",
        f"expected: {tv!r}\ngot:      {dv!r}",
    )


def _check_matches_python(d_np, d_py, what, rule=None, tol=None):
    check.equal(d_np.shape, d_py.shape, label=f"{what} shape vs python device")
    check.that(
        d_np.dtype is d_py.dtype,
        f"{what} dtype vs python device: {d_np.dtype} != {d_py.dtype}",
    )
    if tol is None:
        tol = 0.0 if d_np.dtype.category < 2 else (1e-5 if d_np.dtype is dd.float32 else 1e-12)
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(d_np.tolist(), d_py.tolist(), tol),
        f"{what}: numpy device disagrees with python device{suffix}",
        f"python: {d_py.tolist()!r}\nnumpy:  {d_np.tolist()!r}",
    )


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-5, 5) for _ in range(n)]
    return [round(rng.uniform(-2.5, 2.5), 3) for _ in range(n)]


def _make_triple(rng, shape, dtype, dev_np):
    flat = _rand_values(rng, math.prod(shape), dtype)
    d_np = dd.tensor(flat, dtype=dtype, device=dev_np).reshape(shape)
    d_py = dd.tensor(flat, dtype=dtype, device="python").reshape(shape)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(shape)
    return d_np, d_py, t


def _make_strided_triple(rng, shape, dtype, dev_np):
    if not shape or 0 in shape:
        if 0 in shape:
            return (
                dd.zeros(shape, dtype=dtype, device=dev_np),
                dd.zeros(shape, dtype=dtype, device="python"),
                torch.zeros(shape, dtype=TORCH_DTYPE[dtype]),
            )
        v = _rand_values(rng, 1, dtype)[0]
        return (
            dd.tensor(v, dtype=dtype, device=dev_np),
            dd.tensor(v, dtype=dtype, device="python"),
            torch.tensor(v, dtype=TORCH_DTYPE[dtype]),
        )
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    d_np = dd.tensor(flat, dtype=dtype, device=dev_np).reshape(big)
    d_py = dd.tensor(flat, dtype=dtype, device="python").reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d_np[steps].permute(*back), d_py[steps].permute(*back), t[steps].permute(*back)


def _check_repeated_put(got, initial, pairs, label):
    """Verify put contract: untouched cells stay initial; repeated cells hold one written value."""
    written = {}
    for pos, val in pairs:
        written.setdefault(pos, set()).add(val)
    check.equal(len(got), len(initial), label=f"{label} length")
    for idx, (g, init) in enumerate(zip(got, initial)):
        if idx not in written:
            check.equal(g, init, label=f"{label}: untouched cell {idx}")
        else:
            allowed = written[idx]
            check.that(
                g in allowed,
                f"{label}: cell {idx} got {g!r}, expected one of {sorted(allowed)!r}",
            )


@case("worked example: direct take, put, and put_add", public=True)
def worked_example(ctx):
    dev = dd.device("numpy")

    # 1. Direct take with repeated positions
    src_buf = dev.upload([10.0, 20.0, 30.0, 40.0, 50.0], dd.float32)
    pos_buf = dev.upload([3, 0, 3, 4, 1, 2], dd.int64)
    out_buf = dev.allocate(6, dd.float32)
    dev.take(
        dd.View(out_buf, 0, (2, 3), (3, 1)),
        src_buf,
        dd.View(pos_buf, 0, (2, 3), (3, 1)),
    )
    check.equal(
        dev.download(out_buf),
        [40.0, 10.0, 40.0, 50.0, 20.0, 30.0],
        label="worked example take",
    )

    # 2. Direct put_add on float32 with repeated index
    dst_add = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float32)
    p2 = dev.upload([1, 3, 1], dd.int64)
    v2 = dev.upload([10.0, 20.0, 30.0], dd.float32)
    dev.put_add(dst_add, dd.View(p2, 0, (3,), (1,)), dd.View(v2, 0, (3,), (1,)))
    check.equal(
        dev.download(dst_add),
        [1.0, 42.0, 3.0, 24.0],
        label="worked example put_add (must use unbuffered np.add.at)",
    )

    # 3. Direct put with repeated index (any written value allowed at repeated cell)
    dst_put = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float32)
    dev.put(dst_put, dd.View(p2, 0, (3,), (1,)), dd.View(v2, 0, (3,), (1,)))
    _check_repeated_put(
        dev.download(dst_put),
        [1.0, 2.0, 3.0, 4.0],
        [(1, 10.0), (3, 20.0), (1, 30.0)],
        "worked example put",
    )

    # 4. Direct put_add on bool (logical OR)
    b_dst = dev.upload([False, False, True], dd.bool)
    bp = dev.upload([0, 0, 1], dd.int64)
    bv = dev.upload([False, True, False], dd.bool)
    dev.put_add(b_dst, dd.View(bp, 0, (3,), (1,)), dd.View(bv, 0, (3,), (1,)))
    check.equal(
        dev.download(b_dst),
        [True, False, True],
        label="worked example bool put_add (logical OR)",
    )


@case("take across all dtypes, strided views, 0-D, and empty shapes", public=True)
def take_strided_and_dtypes(ctx):
    dev = dd.device("numpy")

    # Direct take with transposed/offset positions and strided/offset dst
    src_buf = dev.upload([100, 101, 102, 103, 104, 105], dd.int64)
    # 2x3 positions stored transposed with offset 1: logical [[4, 1, 5], [0, 3, 2]]
    pos_buf = dev.upload([99, 4, 0, 1, 3, 5, 2], dd.int64)
    pos_view = dd.View(pos_buf, 1, (2, 3), (1, 2))
    # dst stored with offset 2 and step 2 in a 15-element sentinel buffer
    dst_buf = dev.upload([-1] * 15, dd.int64)
    dst_view = dd.View(dst_buf, 2, (2, 3), (6, 2))
    dev.take(dst_view, src_buf, pos_view)
    check.equal(
        dev.download(dst_buf),
        [-1, -1, 104, -1, 101, -1, 105, -1, 100, -1, 103, -1, 102, -1, -1],
        label="take with transposed/offset positions and strided/offset dst",
    )

    # 0-D take and empty take
    dst_0d = dev.upload([0.0, 7.0, 0.0], dd.float64)
    pos_0d = dev.upload([9, 2], dd.int64)
    src_0d = dev.upload([1.5, 2.5, 3.5], dd.float64)
    dev.take(dd.View(dst_0d, 1, (), ()), src_0d, dd.View(pos_0d, 1, (), ()))
    check.equal(dev.download(dst_0d), [0.0, 3.5, 0.0], label="0-D take with offsets")

    empty_dst = dev.upload([5.0, 6.0], dd.float32)
    dev.take(
        dd.View(empty_dst, 0, (2, 0), (0, 1)),
        dev.upload([1.0], dd.float32),
        dd.View(dev.allocate(0, dd.int64), 0, (2, 0), (0, 1)),
    )
    check.equal(dev.download(empty_dst), [5.0, 6.0], label="empty take leaves dst untouched")


@case("put and put_add edge cases: repeated indices, bool OR, int64 wrap, 0-D, empty", public=True)
def put_and_put_add_edge_cases(ctx):
    dev = dd.device("numpy")

    # Bool put_add must be unbuffered logical OR:
    # cell 0 gets [True, False] -> True (catches buffered |=)
    # cell 1 gets [True, True] starting from False -> True (catches logical_xor.at)
    # cell 2 starts True, gets [True] -> True (catches logical_xor.at)
    b_dst = dev.upload([False, False, True, False], dd.bool)
    bp = dev.upload([0, 0, 1, 1, 2], dd.int64)
    bv = dev.upload([True, False, True, True, True], dd.bool)
    dev.put_add(b_dst, dd.View(bp, 0, (5,), (1,)), dd.View(bv, 0, (5,), (1,)))
    check.equal(
        dev.download(b_dst),
        [True, True, True, False],
        label="bool put_add must use unbuffered np.logical_or.at (True|False=True, True|True=True)",
    )

    # int64 put_add overflow wraps modulo 2^64 without warnings
    i_dst = dev.upload([2**63 - 1, 0], dd.int64)
    ip = dev.upload([0, 0], dd.int64)
    iv = dev.upload([1, 2], dd.int64)
    dev.put_add(i_dst, dd.View(ip, 0, (2,), (1,)), dd.View(iv, 0, (2,), (1,)))
    check.equal(dev.download(i_dst), [-(2**63) + 2, 0], label="int64 put_add overflow wraparound")

    # Repeated-index put via direct kernel call and via index_put_(accumulate=False)
    r_dst = dev.upload([9.0, 8.0, 7.0, 6.0], dd.float64)
    rp = dev.upload([2, 0, 2, 2], dd.int64)
    rv = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float64)
    dev.put(r_dst, dd.View(rp, 0, (4,), (1,)), dd.View(rv, 0, (4,), (1,)))
    _check_repeated_put(
        dev.download(r_dst),
        [9.0, 8.0, 7.0, 6.0],
        [(2, 1.0), (0, 2.0), (2, 3.0), (2, 4.0)],
        "direct put with repeated indices",
    )

    # 0-D and empty put / put_add
    d0 = dev.upload([10.0, 20.0], dd.float32)
    p0 = dev.upload([9, 1], dd.int64)
    s0 = dev.upload([99.0, 5.0], dd.float32)
    dev.put_add(d0, dd.View(p0, 1, (), ()), dd.View(s0, 1, (), ()))
    check.equal(dev.download(d0), [10.0, 25.0], label="0-D put_add with offsets")
    dev.put(d0, dd.View(p0, 1, (), ()), dd.View(s0, 1, (), ()))
    check.equal(dev.download(d0), [10.0, 5.0], label="0-D put with offsets")

    dev.put(d0, dd.View(dev.allocate(0, dd.int64), 0, (0,), (1,)), dd.View(dev.allocate(0, dd.float32), 0, (0,), (1,)))
    dev.put_add(d0, dd.View(dev.allocate(0, dd.int64), 0, (0,), (1,)), dd.View(dev.allocate(0, dd.float32), 0, (0,), (1,)))
    check.equal(dev.download(d0), [10.0, 5.0], label="empty put and put_add leave buffer untouched")


@case("end-to-end indexing, mask, gather, scatter_, scatter_add_, index_put_, index_add_", public=True)
def indexing_and_scatter_ops(ctx):
    rng = random.Random(40)
    dev = dd.device("numpy")

    for dt in ALL_DTYPES:
        d_np, d_py, t = _make_strided_triple(rng, (4, 5, 3), dt, dev)
        idx0_np = dd.tensor([[0, 2], [3, 1]], dtype=dd.int64, device=dev)
        idx1_np = dd.tensor([4, 1], dtype=dd.int64, device=dev)
        idx0_py = idx0_np.to("python")
        idx1_py = idx1_np.to("python")
        tidx0 = torch.tensor([[0, 2], [3, 1]], dtype=torch.int64)
        tidx1 = torch.tensor([4, 1], dtype=torch.int64)

        _check_tensor(d_np[idx0_np, idx1_np], t[tidx0, tidx1], f"advanced index {dt.name}")
        _check_matches_python(d_np[idx0_np, idx1_np], d_py[idx0_py, idx1_py], f"advanced index {dt.name}")
        _check_tensor(d_np.index_select(1, idx1_np), t.index_select(1, tidx1), f"index_select {dt.name}")

        g_np = dd.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=dd.int64, device=dev)
        tg = torch.tensor([[[0, 2], [1, 0]], [[2, 1], [0, 2]]], dtype=torch.int64)
        _check_tensor(d_np[:2, :2].gather(2, g_np), t[:2, :2].gather(2, tg), f"gather {dt.name}")

        mask_np, mask_py, tmask = _make_triple(rng, (4, 5), dd.bool, dev)
        _check_tensor(d_np[mask_np], t[tmask], f"mask index {dt.name}")
        _check_matches_python(d_np[mask_np], d_py[mask_py], f"mask index {dt.name}")

        # Unique-index assignment and scatter_
        base_np, base_py, base_t = _make_triple(rng, (5, 3), dt, dev)
        u_idx_np = dd.tensor([3, 1, 4], dtype=dd.int64, device=dev)
        tu_idx = torch.tensor([3, 1, 4], dtype=torch.int64)
        put_src_np, put_src_py, put_src_t = _make_strided_triple(rng, (3, 3), dt, dev)
        base_np[u_idx_np] = put_src_np
        base_py[u_idx_np.to("python")] = put_src_py
        base_t[tu_idx] = put_src_t
        _check_tensor(base_np, base_t, f"setitem tensor {dt.name}")
        _check_matches_python(base_np, base_py, f"setitem tensor {dt.name}")

        sc_np = dd.zeros((3, 4), dtype=dt, device=dev)
        sc_t = torch.zeros((3, 4), dtype=TORCH_DTYPE[dt])
        su_idx_np = dd.tensor([[3, 0, 1], [2, 1, 0], [0, 3, 2]], dtype=dd.int64, device=dev)
        tsu_idx = torch.tensor([[3, 0, 1], [2, 1, 0], [0, 3, 2]], dtype=torch.int64)
        sv_np, _, sv_t = _make_strided_triple(rng, (3, 3), dt, dev)
        sc_np.scatter_(1, su_idx_np, sv_np)
        sc_t.scatter_(1, tsu_idx, sv_t)
        _check_tensor(sc_np, sc_t, f"scatter_ unique {dt.name}")

        # Repeated-index index_add_, scatter_add_, and index_put_(accumulate=True)
        rep_np = dd.tensor([0, 2, 0, 2, 0], dtype=dd.int64, device=dev)
        trep = torch.tensor([0, 2, 0, 2, 0], dtype=torch.int64)
        add_src_np, add_src_py, add_src_t = _make_strided_triple(rng, (5, 3), dt, dev)
        base_np.index_add_(0, rep_np, add_src_np)
        base_py.index_add_(0, rep_np.to("python"), add_src_py)
        base_t.index_add_(0, trep, add_src_t)
        _check_tensor(base_np, base_t, f"index_add_ repeated {dt.name}")
        _check_matches_python(base_np, base_py, f"index_add_ repeated {dt.name}")

        sca_np = dd.zeros((3, 4), dtype=dt, device=dev)
        sca_t = torch.zeros((3, 4), dtype=TORCH_DTYPE[dt])
        srep_np = dd.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=dd.int64, device=dev)
        tsrep = torch.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=torch.int64)
        sca_np.scatter_add_(1, srep_np, sv_np)
        sca_t.scatter_add_(1, tsrep, sv_t)
        _check_tensor(sca_np, sca_t, f"scatter_add_ repeated {dt.name}")

        ip_np = dd.zeros((4, 3), dtype=dt, device=dev)
        ip_t = torch.zeros((4, 3), dtype=TORCH_DTYPE[dt])
        ip_idx_np = dd.tensor([1, 1, 3, 1], dtype=dd.int64, device=dev)
        tip_idx = torch.tensor([1, 1, 3, 1], dtype=torch.int64)
        ip_val_np, _, ip_val_t = _make_strided_triple(rng, (4, 3), dt, dev)
        ip_np.index_put_((ip_idx_np,), ip_val_np, accumulate=True)
        ip_t.index_put_((tip_idx,), ip_val_t, accumulate=True)
        _check_tensor(ip_np, ip_t, f"index_put_ accumulate=True {dt.name}")


@case("direct strided/offset/broadcast positions and src in put and put_add")
def direct_strided_kernel_positions(ctx):
    dev = dd.device("numpy")
    py_dev = dd.device("python")

    # Transposed, offset positions (shape (2, 3), strides (1, 2), offset 1)
    # and broadcast/strided src (shape (2, 3), strides (3, 0), offset 1)
    pos_raw = [99, 5, 1, 3, 2, 0, 4]
    src_raw = [999.0, 10.0, 0.0, 0.0, 20.0, 0.0, 0.0]

    for kernel_name in ("put", "put_add"):
        dst_np = dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float64)
        dst_py = py_dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float64)
        p_np = dev.upload(pos_raw, dd.int64)
        p_py = py_dev.upload(pos_raw, dd.int64)
        s_np = dev.upload(src_raw, dd.float64)
        s_py = py_dev.upload(src_raw, dd.float64)

        getattr(dev, kernel_name)(
            dst_np,
            dd.View(p_np, 1, (2, 3), (1, 2)),
            dd.View(s_np, 1, (2, 3), (3, 0)),
        )
        getattr(py_dev, kernel_name)(
            dst_py,
            dd.View(p_py, 1, (2, 3), (1, 2)),
            dd.View(s_py, 1, (2, 3), (3, 0)),
        )
        check.equal(
            dev.download(dst_np),
            py_dev.download(dst_py),
            label=f"direct {kernel_name} with transposed positions and strided/broadcast src",
        )

    # Broadcast positions (stride 0) into put_add accumulates every repeated write
    dst_b_np = dev.upload([10.0, 20.0, 30.0], dd.float32)
    p_b_np = dev.upload([9, 1], dd.int64)
    s_b_np = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float32)
    dev.put_add(
        dst_b_np,
        dd.View(p_b_np, 1, (2, 2), (0, 0)),
        dd.View(s_b_np, 0, (2, 2), (2, 1)),
    )
    check.equal(
        dev.download(dst_b_np),
        [10.0, 30.0, 30.0],
        label="direct put_add with broadcast stride-0 positions accumulates all 4 values",
    )

    # Same-buffer aliasing in take, put, and put_add (must gather before writing)
    buf_take = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float64)
    rev_pos = dev.upload([3, 2, 1, 0], dd.int64)
    dev.take(
        dd.View(buf_take, 0, (4,), (1,)),
        buf_take,
        dd.View(rev_pos, 0, (4,), (1,)),
    )
    check.equal(
        dev.download(buf_take),
        [40.0, 30.0, 20.0, 10.0],
        label="same-buffer take (dst.buffer is src_buffer) must gather before writing",
    )

    buf_put = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float64)
    dev.put(
        buf_put,
        dd.View(rev_pos, 0, (4,), (1,)),
        dd.View(buf_put, 0, (4,), (1,)),
    )
    check.equal(
        dev.download(buf_put),
        [40.0, 30.0, 20.0, 10.0],
        label="same-buffer put (dst_buffer is src.buffer) must gather before writing",
    )

    buf_pa = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float64)
    pa_pos = dev.upload([1, 2, 1, 0], dd.int64)
    dev.put_add(
        buf_pa,
        dd.View(pa_pos, 0, (4,), (1,)),
        dd.View(buf_pa, 0, (4,), (1,)),
    )
    check.equal(
        dev.download(buf_pa),
        [50.0, 60.0, 50.0, 40.0],
        label="same-buffer put_add (dst_buffer is src.buffer) must gather before accumulating",
    )


@case("full dyad conformance battery: numpy matches python device and PyTorch 2.15")
def dyad_full_conformance_battery(ctx):
    rng = random.Random(42)
    dev = dd.device("numpy")

    # 1. Creation, views, slicing, cat/stack/split/chunk/unbind
    a_np, a_py, ta = _make_triple(rng, (3, 4, 2), dd.float32, dev)
    b_np, b_py, tb = _make_triple(rng, (3, 4, 2), dd.float32, dev)
    view_np = a_np.permute(2, 0, 1)[:, 1:, ::2]
    view_py = a_py.permute(2, 0, 1)[:, 1:, ::2]
    view_t = ta.permute(2, 0, 1)[:, 1:, ::2]
    _check_tensor(view_np, view_t, "conformance permute+slice")
    _check_matches_python(view_np, view_py, "conformance permute+slice")

    cat_np = dd.cat([a_np, b_np], dim=1)
    cat_py = dd.cat([a_py, b_py], dim=1)
    cat_t = torch.cat([ta, tb], dim=1)
    _check_tensor(cat_np, cat_t, "conformance cat")
    _check_matches_python(cat_np, cat_py, "conformance cat")

    stk_np = dd.stack([a_np, b_np], dim=0)
    stk_py = dd.stack([a_py, b_py], dim=0)
    stk_t = torch.stack([ta, tb], dim=0)
    _check_tensor(stk_np, stk_t, "conformance stack")
    _check_matches_python(stk_np, stk_py, "conformance stack")

    for i, (sn, sp, st) in enumerate(zip(cat_np.split(3, dim=1), cat_py.split(3, dim=1), cat_t.split(3, dim=1))):
        _check_tensor(sn, st, f"conformance split[{i}]")
        _check_matches_python(sn, sp, f"conformance split[{i}]")

    # 2. Elementwise, where, masked_fill, reductions, matmul, nonzero
    cond_np = a_np > b_np
    cond_py = a_py > b_py
    cond_t = ta > tb
    sel_np = dd.where(cond_np, a_np.tanh() + 1.0, (b_np * 0.5).exp())
    sel_py = dd.where(cond_py, a_py.tanh() + 1.0, (b_py * 0.5).exp())
    sel_t = torch.where(cond_t, ta.tanh() + 1.0, (tb * 0.5).exp())
    _check_tensor(sel_np, sel_t, "conformance where+elementwise")
    _check_matches_python(sel_np, sel_py, "conformance where+elementwise")
    _check_tensor(cond_np.nonzero(), cond_t.nonzero(), "conformance nonzero")

    mf_np = a_np.masked_fill(cond_np, -9.0)
    mf_t = ta.masked_fill(cond_t, -9.0)
    _check_tensor(mf_np, mf_t, "conformance masked_fill")

    red_np = (sel_np.mT @ a_np).sum(dim=1) + sel_np.amax(dim=1)
    red_py = (sel_py.mT @ a_py).sum(dim=1) + sel_py.amax(dim=1)
    red_t = (sel_t.mT @ ta).sum(dim=1) + sel_t.amax(dim=1)
    _check_tensor(red_np, red_t, "conformance matmul+reductions")
    _check_matches_python(red_np, red_py, "conformance matmul+reductions")

    # 3. Full RNN language model forward pass + loss in float32 and float64
    v_sz, d_emb, h_dim, b_sz, seq_len = 10, 6, 8, 3, 5
    toks = [[(b + step) % v_sz for step in range(seq_len)] for b in range(b_sz)]
    tgts = [[(b + step + 1) % v_sz for step in range(seq_len)] for b in range(b_sz)]

    for dt in (dd.float32, dd.float64):
        rng_p = random.Random(99)
        rng_n = random.Random(99)
        params_p = [
            dd.randn(v_sz, d_emb, generator=rng_p, dtype=dt, device="python"),
            dd.randn(d_emb, h_dim, generator=rng_p, dtype=dt, device="python"),
            dd.randn(h_dim, h_dim, generator=rng_p, dtype=dt, device="python"),
            dd.randn(h_dim, generator=rng_p, dtype=dt, device="python"),
            dd.randn(h_dim, v_sz, generator=rng_p, dtype=dt, device="python"),
            dd.randn(v_sz, generator=rng_p, dtype=dt, device="python"),
        ]
        params_n = [
            dd.randn(v_sz, d_emb, generator=rng_n, dtype=dt, device=dev),
            dd.randn(d_emb, h_dim, generator=rng_n, dtype=dt, device=dev),
            dd.randn(h_dim, h_dim, generator=rng_n, dtype=dt, device=dev),
            dd.randn(h_dim, generator=rng_n, dtype=dt, device=dev),
            dd.randn(h_dim, v_sz, generator=rng_n, dtype=dt, device=dev),
            dd.randn(v_sz, generator=rng_n, dtype=dt, device=dev),
        ]
        loss_p = dd.rnn_language_model_loss(
            *params_p,
            dd.tensor(toks, dtype=dd.int64, device="python"),
            dd.tensor(tgts, dtype=dd.int64, device="python"),
            dd.zeros((b_sz, h_dim), dtype=dt, device="python"),
        )
        loss_n = dd.rnn_language_model_loss(
            *params_n,
            dd.tensor(toks, dtype=dd.int64, device=dev),
            dd.tensor(tgts, dtype=dd.int64, device=dev),
            dd.zeros((b_sz, h_dim), dtype=dt, device=dev),
        )
        _check_matches_python(
            loss_n,
            loss_p,
            f"rnn_language_model_loss ({dt.name})",
            rule="full dyad forward pass on numpy must match python device",
        )


@case("random strided gather, mask, index_add_, and scatter_add_ match PyTorch")
def random_positions_property(ctx):
    dev = dd.device("numpy")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice(ALL_DTYPES)
        n_rows, n_cols = py_rng.randint(3, 6), py_rng.randint(2, 5)
        x_np, x_py, tx = _make_strided_triple(py_rng, (n_rows, n_cols), dt, dev)

        k = py_rng.randint(2, 7)
        idx_list = [py_rng.randrange(n_rows) for _ in range(k)]
        idx_np = dd.tensor(idx_list, dtype=dd.int64, device=dev)
        idx_py = dd.tensor(idx_list, dtype=dd.int64, device="python")
        tidx = torch.tensor(idx_list, dtype=torch.int64)

        _check_tensor(x_np[idx_np], tx[tidx], f"random take {dt.name}")
        _check_matches_python(x_np[idx_np], x_py[idx_py], f"random take {dt.name}")

        src_np, src_py, tsrc = _make_strided_triple(py_rng, (k, n_cols), dt, dev)
        acc_np = dd.zeros((n_rows, n_cols), dtype=dt, device=dev)
        acc_py = dd.zeros((n_rows, n_cols), dtype=dt, device="python")
        tacc = torch.zeros((n_rows, n_cols), dtype=TORCH_DTYPE[dt])
        acc_np.index_add_(0, idx_np, src_np)
        acc_py.index_add_(0, idx_py, src_py)
        tacc.index_add_(0, tidx, tsrc)
        _check_tensor(acc_np, tacc, f"random index_add_ {dt.name}")
        _check_matches_python(acc_np, acc_py, f"random index_add_ {dt.name}")

        mask_np, mask_py, tmask = _make_strided_triple(py_rng, (n_rows, n_cols), dd.bool, dev)
        _check_tensor(x_np[mask_np], tx[tmask], f"random mask index {dt.name}")
        _check_matches_python(x_np[mask_np], x_py[mask_py], f"random mask index {dt.name}")

    check.forall(prop, trials=12)
