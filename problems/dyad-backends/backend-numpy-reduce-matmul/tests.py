"""Tests for backend-numpy-reduce-matmul, a lesson of the chain `backends`."""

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


def _check_matches_python(d_np, d_py, what, tol=None):
    check.equal(d_np.shape, d_py.shape, label=f"{what} shape vs python device")
    check.that(d_np.dtype is d_py.dtype, f"{what} dtype vs python device: {d_np.dtype} != {d_py.dtype}")
    if tol is None:
        tol = 0.0 if d_np.dtype.category < 2 else (1e-5 if d_np.dtype is dd.float32 else 1e-12)
    check.that(
        _close(d_np.tolist(), d_py.tolist(), tol),
        f"{what}: numpy device disagrees with python device",
        f"python: {d_py.tolist()!r}\nnumpy:  {d_np.tolist()!r}",
    )


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-4, 4) for _ in range(n)]
    return [round(rng.uniform(-2.5, 2.5), 3) for _ in range(n)]


def _make_strided_triple(rng, shape, dtype, dev_np):
    if not shape or 0 in shape:
        if 0 in shape:
            t = torch.zeros(shape, dtype=TORCH_DTYPE[dtype])
            d_np = dd.zeros(shape, dtype=dtype, device=dev_np)
            d_py = dd.zeros(shape, dtype=dtype, device="python")
            return d_np, d_py, t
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


@case("worked example: stride-0 reduce and batched matmul", public=True)
def worked_example(ctx):
    dev = dd.device("numpy")

    # Part 1: direct stride-0 reduce with non-zero initial accumulator
    src_buf = dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float32)
    dst_buf = dev.upload([10.0, 20.0], dd.float32)
    dev.reduce("add", dd.View(dst_buf, 0, (2, 3), (1, 0)), dd.View(src_buf, 0, (2, 3), (3, 1)))
    check.equal(
        dev.download(dst_buf),
        [16.0, 35.0],
        label="direct reduce('add') into initial [10, 20] (must use unbuffered ufunc.at and preserve initial dst)",
    )

    x = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    check.equal(x.sum(dim=1).tolist(), [6.0, 15.0], label="x.sum(dim=1)")

    # Part 2: batched matmul
    ma = dd.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]],
        dtype=dd.float32,
        device=dev,
    )
    mb = dd.tensor(
        [[[1.0, 0.0], [2.0, 1.0]], [[3.0, 1.0], [1.0, 4.0]]],
        dtype=dd.float32,
        device=dev,
    )
    check.equal(
        (ma @ mb).tolist(),
        [[[5.0, 2.0], [11.0, 4.0], [17.0, 6.0]], [[6.0, 2.0], [2.0, 8.0], [4.0, 5.0]]],
        label="batched (2, 3, 2) @ (2, 2, 2) matmul",
    )


@case("all 6 reduce ops across dtypes, dims, keepdim, and strided views", public=True)
def reduce_all_ops_and_dims(ctx):
    rng = random.Random(30)
    dev = dd.device("numpy")

    for dt in (dd.float32, dd.float64, dd.int64):
        d_np, d_py, t = _make_strided_triple(rng, (2, 3, 4), dt, dev)
        for dim in (None, 0, 1, -1, (0, 2)):
            for keepdim in (False, True):
                if dim is None and keepdim:
                    continue
                kw = {} if dim is None else {"dim": dim, "keepdim": keepdim}
                for name, fn in [
                    ("sum", lambda x, kw=kw: x.sum(**kw)),
                    ("amax", lambda x, kw=kw: x.amax(**kw)),
                    ("amin", lambda x, kw=kw: x.amin(**kw)),
                ]:
                    got = fn(d_np)
                    _check_tensor(got, fn(t), f"{name} {dt.name} dim={dim} keepdim={keepdim}")
                    _check_matches_python(got, fn(d_py), f"{name} {dt.name} dim={dim} keepdim={keepdim}")
                if dt.is_floating_point:
                    got = d_np.mean(**kw)
                    _check_tensor(got, t.mean(**kw), f"mean {dt.name} dim={dim} keepdim={keepdim}")
        # prod, argmax, argmin, max(dim), min(dim)
        _check_tensor(d_np.prod(), t.prod(), f"prod all {dt.name}")
        _check_tensor(d_np.prod(dim=1, keepdim=True), t.prod(dim=1, keepdim=True), f"prod dim=1 {dt.name}")
        _check_tensor(d_np.argmax(dim=2), t.argmax(dim=2), f"argmax dim=2 {dt.name}")
        _check_tensor(d_np.argmin(dim=1), t.argmin(dim=1), f"argmin dim=1 {dt.name}")
        mv_np, mv_t = d_np.max(dim=1), t.max(dim=1)
        _check_tensor(mv_np.values, mv_t.values, f"max(dim=1).values {dt.name}")
        _check_tensor(mv_np.indices, mv_t.indices, f"max(dim=1).indices {dt.name}")
        mn_np, mn_t = d_np.min(dim=2), t.min(dim=2)
        _check_tensor(mn_np.values, mn_t.values, f"min(dim=2).values {dt.name}")
        _check_tensor(mn_np.indices, mn_t.indices, f"min(dim=2).indices {dt.name}")

    # Bool reductions (all, any, sum)
    db_np, db_py, tb = _make_strided_triple(rng, (2, 3, 4), dd.bool, dev)
    for dim in (None, 0, 1, (0, 2)):
        _check_tensor(db_np.all(dim=dim), tb.all(dim=dim), f"bool all dim={dim}")
        _check_tensor(db_np.any(dim=dim), tb.any(dim=dim), f"bool any dim={dim}")
        _check_tensor(db_np.sum(dim=dim), tb.sum(dim=dim), f"bool sum dim={dim}")
        _check_matches_python(db_np.all(dim=dim), db_py.all(dim=dim), f"bool all dim={dim}")


@case("reduce edge cases: NaN propagation, ties, 0-D, empty, and int64 wraparound", public=True)
def reduce_edge_cases(ctx):
    dev = dd.device("numpy")

    # NaN propagation in amax/amin/argmax + ties in argmax (lowest index wins)
    vals = [[1.0, float("nan"), 3.0], [-5.0, -2.0, -2.0], [float("nan"), 0.0, 1.0]]
    dn = dd.tensor(vals, dtype=dd.float32, device=dev)
    tn = torch.tensor(vals, dtype=torch.float32)
    _check_tensor(
        dn.amax(dim=1),
        tn.amax(dim=1),
        "amax with NaN",
        rule="maximum reduction must propagate NaN (use np.maximum.at, not np.fmax.at)",
    )
    _check_tensor(dn.amin(dim=1), tn.amin(dim=1), "amin with NaN")
    _check_tensor(dn.argmax(dim=1), tn.argmax(dim=1), "argmax with NaN and ties")

    # 0-D and empty reductions
    d0 = dd.tensor(5.25, dtype=dd.float64, device=dev)
    check.equal(d0.sum().item(), 5.25, label="0-D sum")
    check.equal(d0.prod().item(), 5.25, label="0-D prod")
    de = dd.zeros((2, 0, 3), dtype=dd.float32, device=dev)
    _check_tensor(de.sum(dim=1), torch.zeros((2, 0, 3)).sum(dim=1), "empty sum dim=1 (identity 0)")
    _check_tensor(de.prod(dim=1), torch.zeros((2, 0, 3)).prod(dim=1), "empty prod dim=1 (identity 1)")

    # Direct strided/offset dst in dev.reduce
    dst_buf = dev.upload([99.0, 1.0, 99.0, 2.0, 99.0], dd.float64)
    src_buf = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float64)
    dev.reduce("add", dd.View(dst_buf, 1, (2, 2), (2, 0)), dd.View(src_buf, 0, (2, 2), (2, 1)))
    check.equal(
        dev.download(dst_buf),
        [99.0, 31.0, 99.0, 72.0, 99.0],
        label="direct reduce into offset strided dst leaves surrounding cells untouched",
    )

    # int64 sum and mul wraparound (must not cast through float64)
    di = dd.tensor([2**63 - 1, 1, 5], dtype=dd.int64, device=dev)
    ti = torch.tensor([2**63 - 1, 1, 5], dtype=torch.int64)
    _check_tensor(di.sum(), ti.sum(), "int64 sum wraparound")

    dmul = dd.tensor([2**62 + 1, 3], dtype=dd.int64, device=dev)
    tmul = torch.tensor([2**62 + 1, 3], dtype=torch.int64)
    _check_tensor(dmul.prod(), tmul.prod(), "int64 prod wraparound")

    # Same-buffer overlap: dst.buffer is src.buffer (must gather src before accumulating)
    sb = dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float64)
    # src positions: [0, 2, 4, 1, 3, 5] -> values [1, 3, 5, 2, 4, 6]
    # dst positions: [1, 1, 1, 2, 2, 2] -> starts at [2, 3], becomes [2+9=11, 3+12=15]
    dev.reduce("add", dd.View(sb, 1, (2, 3), (1, 0)), dd.View(sb, 0, (2, 3), (1, 2)))
    check.equal(
        dev.download(sb),
        [1.0, 11.0, 15.0, 4.0, 5.0, 6.0],
        label="same-buffer dev.reduce must gather src before updating dst",
    )


@case("matmul across 1-D, 2-D, batched, broadcast, strided, and zero-size shapes", public=True)
def matmul_shapes_and_dtypes(ctx):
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
            da_np, da_py, ta = _make_strided_triple(rng, sa, dt, dev)
            db_np, db_py, tb = _make_strided_triple(rng, sb, dt, dev)
            got = da_np @ db_np
            _check_tensor(got, ta @ tb, f"matmul {sa} @ {sb} ({dt.name})")
            _check_matches_python(got, da_py @ db_py, f"matmul {sa} @ {sb} ({dt.name})")


@case("direct dev.matmul handles m==0 zero-fill, non-contiguous dst, and broadcast batch strides")
def matmul_direct_edge_cases(ctx):
    dev = dd.device("numpy")

    # 1. m == 0 must explicitly zero dst (even when dst starts non-zero!)
    dst_buf = dev.upload([7.0, 8.0, 9.0, 10.0, 11.0, 12.0], dd.float32)
    a_buf = dev.allocate(0, dd.float32)
    b_buf = dev.allocate(0, dd.float32)
    dev.matmul(
        dd.View(dst_buf, 1, (1, 2, 2), (4, 2, 1)),
        dd.View(a_buf, 0, (1, 2, 0), (0, 0, 1)),
        dd.View(b_buf, 0, (1, 0, 2), (0, 2, 1)),
    )
    check.equal(
        dev.download(dst_buf),
        [7.0, 0.0, 0.0, 0.0, 0.0, 12.0],
        label="dev.matmul with m==0 must fill dst cells with 0 and leave neighbors untouched",
    )

    # 2. Non-contiguous, offset dst with stride-0 broadcast batch on b and transposed a
    a_buf2 = dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0], dd.float64)
    # a shape (2, 2, 3), transposed inner matrix (strides (6, 1, 2))
    a_v = dd.View(a_buf2, 0, (2, 2, 3), (6, 1, 2))
    b_buf2 = dev.upload([1.0, 0.0, 2.0, 1.0, -1.0, 3.0], dd.float64)
    # b shape (2, 3, 2) with batch stride 0 (shared across both batches)
    b_v = dd.View(b_buf2, 0, (2, 3, 2), (0, 2, 1))
    # dst shape (2, 2, 2) laid into a 20-element buffer with offset 2 and step 2 on last axis
    dst_buf2 = dev.upload([-1.0] * 20, dd.float64)
    dst_v = dd.View(dst_buf2, 2, (2, 2, 2), (8, 4, 2))
    dev.matmul(dst_v, a_v, b_v)

    # Reference via python device on identical views
    py_dev = dd.device("python")
    py_a = py_dev.upload(dev.download(a_buf2), dd.float64)
    py_b = py_dev.upload(dev.download(b_buf2), dd.float64)
    py_dst = py_dev.upload([-1.0] * 20, dd.float64)
    py_dev.matmul(
        dd.View(py_dst, 2, (2, 2, 2), (8, 4, 2)),
        dd.View(py_a, 0, (2, 2, 3), (6, 1, 2)),
        dd.View(py_b, 0, (2, 3, 2), (0, 2, 1)),
    )
    check.equal(
        dev.download(dst_buf2),
        py_dev.download(py_dst),
        label="direct dev.matmul with non-contiguous dst, transposed a, and broadcast-batch b",
    )

    # 3. int64 matmul wraparound (must not cast through float64)
    mi_a = dd.tensor([[2**62, 1]], dtype=dd.int64, device=dev)
    mi_b = dd.tensor([[2], [1]], dtype=dd.int64, device=dev)
    ti_a = torch.tensor([[2**62, 1]], dtype=torch.int64)
    ti_b = torch.tensor([[2], [1]], dtype=torch.int64)
    _check_tensor(mi_a @ mi_b, ti_a @ ti_b, "int64 matmul wraparound")


@case("random strided reductions and batched matmuls match PyTorch and python device")
def random_reduce_matmul_property(ctx):
    dev = dd.device("numpy")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice((dd.float32, dd.float64))
        b = py_rng.choice([1, 2, 3])
        n, m, p = py_rng.randint(2, 4), py_rng.randint(2, 4), py_rng.randint(2, 4)
        a_np, a_py, ta = _make_strided_triple(py_rng, (b, n, m), dt, dev)
        b_np, b_py, tb = _make_strided_triple(py_rng, (1, m, p), dt, dev)

        mm_np = a_np @ b_np
        mm_py = a_py @ b_py
        mm_t = ta @ tb
        _check_tensor(mm_np, mm_t, f"random matmul ({b},{n},{m})@(1,{m},{p}) {dt.name}")
        _check_matches_python(mm_np, mm_py, f"random matmul ({b},{n},{m})@(1,{m},{p}) {dt.name}")

        red_np = mm_np.sum(dim=1) + mm_np.amax(dim=1)
        red_py = mm_py.sum(dim=1) + mm_py.amax(dim=1)
        red_t = mm_t.sum(dim=1) + mm_t.amax(dim=1)
        _check_tensor(red_np, red_t, f"random reduce on matmul output {dt.name}")
        _check_matches_python(red_np, red_py, f"random reduce on matmul output {dt.name}")

    check.forall(prop, trials=12)
