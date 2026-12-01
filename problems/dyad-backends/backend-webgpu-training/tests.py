"""Tests for backend-webgpu-training, the culminating milestone of chain `backends`."""

import math
import random

import torch

import dyad as dd
import nabla as nb
from learnai.judge import case, check

TORCH_DTYPE = {
    dd.float32: torch.float32,
    dd.int64: torch.int64,
    dd.bool: torch.bool,
}
GPU_DTYPES = (dd.float32, dd.int64, dd.bool)


def _close(a, b, tol=1e-4):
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


def _check_torch(d, t, what, rule=None, tol=None):
    check.equal(d.shape, tuple(t.shape), label=f"{what} shape")
    check.equal(TORCH_DTYPE[d.dtype], t.dtype, label=f"{what} dtype")
    if tol is None:
        tol = 0.0 if d.dtype.category < 2 else 1e-4
    dv, tv = d.tolist(), t.tolist()
    suffix = f"; {rule}" if rule else ""
    check.that(
        _close(dv, tv, tol),
        f"{what}: WebGPU result disagrees with PyTorch{suffix}",
        f"expected: {tv!r}\ngot:      {dv!r}",
    )


def _rand_values(rng, n, dtype):
    if dtype is dd.bool:
        return [rng.random() < 0.5 for _ in range(n)]
    if dtype is dd.int64:
        return [rng.randint(-10, 10) for _ in range(n)]
    return [round(rng.uniform(-3.0, 3.0), 2) for _ in range(n)]


def _make_pair(rng, shape, dtype, dev):
    n = math.prod(shape) if shape else 1
    flat = _rand_values(rng, n, dtype)
    if not shape:
        return dd.tensor(flat[0], dtype=dtype, device=dev), torch.tensor(
            flat[0], dtype=TORCH_DTYPE[dtype]
        )
    d = dd.tensor(flat, dtype=dtype, device=dev).reshape(shape)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(shape)
    return d, t


def _make_strided_pair(rng, shape, dtype, dev):
    if not shape or 0 in shape:
        return _make_pair(rng, shape, dtype, dev)
    order = list(range(len(shape)))
    rng.shuffle(order)
    big = tuple(2 * shape[d] + 1 for d in order)
    flat = _rand_values(rng, math.prod(big), dtype)
    d = dd.tensor(flat, dtype=dtype, device=dev).reshape(big)
    t = torch.tensor(flat, dtype=TORCH_DTYPE[dtype]).reshape(big)
    steps = (slice(1, None, 2),) * len(shape)
    back = [order.index(axis) for axis in range(len(shape))]
    return d[steps].permute(*back), t[steps].permute(*back)


@case("worked example: put_add, indexing readbacks, and 5-step RNN training vs numpy", public=True, requires="webgpu")
def worked_example_put_add_readbacks_and_rnn(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")

    # 1. Worked example put_add
    f_dst = dd.zeros(4, dtype=dd.float32, device=dev)
    idx = dd.tensor([0, 2, 0, 2, 0], dtype=dd.int64, device=dev)
    vals = dd.tensor([1.5, 2.0, 0.5, 3.0, 4.0], dtype=dd.float32, device=dev)
    f_dst.index_put_((idx,), vals, accumulate=True)
    check.equal(f_dst.tolist(), [6.0, 0.0, 5.0, 0.0], label="worked example float32 put_add")

    # 2. Indexing bounds-check readback telemetry
    table = dd.zeros((8, 4), dtype=dd.float32, device=dev)
    tok = dd.tensor([1, 3, 5], dtype=dd.int64, device=dev)
    dev.reset_stats()
    _ = table[tok]
    check.equal(dev.readbacks, 2, label="table[tok] triggers 2 bounds-check readbacks")
    check.that(dev.dispatches >= 1, f"table[tok] must dispatch GPU shaders, got {dev.dispatches}")

    # 3. Worked example RNN training: unmodified nabla on webgpu matches numpy step for step
    seq = [0, 1, 2, 3, 1, 2]
    _, np_losses = sol.train_rnn_on_device(
        seq, vocab_size=4, embed_dim=4, hidden_dim=6, steps=5, lr=0.12, seed=0, device="numpy"
    )
    dev.reset_stats()
    model, gpu_losses = sol.train_rnn_on_device(
        seq, vocab_size=4, embed_dim=4, hidden_dim=6, steps=5, lr=0.12, seed=0, device="webgpu"
    )
    check.equal(len(gpu_losses), 5, label="train_rnn_on_device must return one loss per step")
    check.that(
        all(p.device is dev and p.dtype is dd.float32 for p in model.parameters()),
        "all trained model parameters must reside on WebGPUDevice in float32",
    )
    check.that(
        dev.dispatches > 100,
        f"expected > 100 GPU compute dispatches during training, got {dev.dispatches}",
    )
    check.that(
        dev.readbacks > 0,
        f"expected positive GPU readbacks from loss.item() and grad norms, got {dev.readbacks}",
    )
    check.allclose(
        gpu_losses[0],
        1.4820,
        rtol=0.0,
        atol=1e-3,
        label="worked example step 0 loss (checks seed and shifted targets)",
    )
    check.that(
        gpu_losses[-1] < 0.3,
        f"worked example final loss should drop below 0.3, got {gpu_losses[-1]:.4f}",
    )
    for step, (nl, gl) in enumerate(zip(np_losses, gpu_losses)):
        check.that(
            abs(nl - gl) < 1e-4,
            f"step {step} loss mismatch between webgpu ({gl:.6f}) and numpy ({nl:.6f})",
        )


@case("take, put, and high-contention atomic put_add across all 3 dtypes, offsets, and aliasing", public=True, requires="webgpu")
def take_put_and_atomic_put_add_stress(ctx):
    dev = dd.device("webgpu")

    # 1. High-contention atomic put_add: 1024 threads colliding into 4 slots!
    n = 1024
    idx = dd.tensor([i % 4 for i in range(n)], dtype=dd.int64, device=dev)

    f_dst = dd.zeros(4, dtype=dd.float32, device=dev)
    f_src = dd.full((n,), 0.25, dtype=dd.float32, device=dev)
    f_dst.index_put_((idx,), f_src, accumulate=True)
    check.equal(
        f_dst.tolist(),
        [64.0, 64.0, 64.0, 64.0],
        label="float32 atomic CAS put_add with 1024 colliding threads into 4 slots",
    )

    i_dst = dd.zeros(4, dtype=dd.int64, device=dev)
    i_src = dd.full((n,), 3, dtype=dd.int64, device=dev)
    i_dst.index_put_((idx,), i_src, accumulate=True)
    check.equal(
        i_dst.tolist(),
        [768, 768, 768, 768],
        label="int64 atomicAdd put_add with 1024 colliding threads into 4 slots",
    )

    b_dst = dd.zeros(4, dtype=dd.bool, device=dev)
    b_src = dd.tensor([i == 5 or i == 502 for i in range(n)], dtype=dd.bool, device=dev)
    b_dst.index_put_((idx,), b_src, accumulate=True)
    check.equal(
        b_dst.tolist(),
        [False, True, True, False],
        label="bool atomicOr put_add must not overwrite True with colliding False writes",
    )

    # 2. Direct take and put with non-zero offsets on positions, src, and dst!
    src_buf = dev.upload([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dd.float32)
    pos_buf = dev.upload([99, 5, 99, 2, 99, 0], dd.int64)
    # positions view starts at offset 1, stride 2 -> [5, 2, 0]
    pos_v = dd.View(pos_buf, 1, (3,), (2,))
    dst_buf = dev.upload([-1.0] * 7, dd.float32)
    # dst view starts at offset 1, stride 2 -> indices 1, 3, 5
    dst_v = dd.View(dst_buf, 1, (3,), (2,))
    dev.take(dst_v, src_buf, pos_v)
    check.equal(
        dev.download(dst_buf),
        [-1.0, 60.0, -1.0, 30.0, -1.0, 10.0, -1.0],
        label="direct take must respect both dst.offset and positions.offset/strides",
    )

    # Direct put with non-zero src.offset and positions.offset
    put_dst = dev.upload([0.0] * 6, dd.float32)
    put_src_buf = dev.upload([-9.0, 11.0, -9.0, 22.0, -9.0, 33.0], dd.float32)
    put_src_v = dd.View(put_src_buf, 1, (3,), (2,))
    dev.put(put_dst, pos_v, put_src_v)
    check.equal(
        dev.download(put_dst),
        [33.0, 0.0, 22.0, 0.0, 0.0, 11.0],
        label="direct put must respect both positions.offset and src.offset/strides",
    )

    # Direct put_add with non-zero positions.offset and src.offset + repeated targets
    pa_pos_buf = dev.upload([99, 5, 99, 2, 99, 5], dd.int64)
    pa_pos_v = dd.View(pa_pos_buf, 1, (3,), (2,))
    pa_dst = dev.upload([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dd.float32)
    dev.put_add(pa_dst, pa_pos_v, put_src_v)
    check.equal(
        dev.download(pa_dst),
        [1.0, 2.0, 25.0, 4.0, 5.0, 50.0],
        label="direct put_add must respect both positions.offset and src.offset/strides",
    )

    # 3. Repeated-index put: assert ONLY that target holds one of the written values (never last-wins!)
    rep_dst = dev.upload([0, 0], dd.int64)
    rep_pos = dd.tensor([0, 0, 0, 1], dtype=dd.int64, device=dev)
    rep_val = dd.tensor([11, 22, 33, 44], dtype=dd.int64, device=dev)
    dev.put(rep_dst, rep_pos._operand(), rep_val._operand())
    got_rep = dev.download(rep_dst)
    check.that(
        got_rep[0] in (11, 22, 33) and got_rep[1] == 44,
        f"repeated-index put slot 0 must be one of (11, 22, 33) and slot 1 == 44, got {got_rep}",
    )

    # 4. Same-buffer aliasing (take, put, and put_add on self buffer) + 0-D + empty (0 dispatches)
    alias_buf = dev.upload([10.0, 20.0, 30.0, 40.0], dd.float32)
    rev_pos = dd.tensor([3, 2, 1, 0], dtype=dd.int64, device=dev)
    dev.take(dd.View(alias_buf, 0, (4,), (1,)), alias_buf, rev_pos._operand())
    check.equal(dev.download(alias_buf), [40.0, 30.0, 20.0, 10.0], label="same-buffer take reversal")

    dev.put(alias_buf, rev_pos._operand(), dd.View(alias_buf, 0, (4,), (1,)))
    check.equal(dev.download(alias_buf), [10.0, 20.0, 30.0, 40.0], label="same-buffer put reversal")

    pa_alias = dev.upload([1.0, 10.0, 100.0, 1000.0], dd.float32)
    rot_pos = dd.tensor([1, 2, 3, 0], dtype=dd.int64, device=dev)
    dev.put_add(pa_alias, rot_pos._operand(), dd.View(pa_alias, 0, (4,), (1,)))
    check.equal(
        dev.download(pa_alias),
        [1001.0, 11.0, 110.0, 1100.0],
        label="same-buffer put_add (src.buffer is dst_buffer) must read GPU snapshot before writing",
    )

    # 0-D take, put, and put_add + empty (0 dispatches)
    s_dst = dev.allocate(1, dd.float32)
    p0 = dd.tensor(2, dtype=dd.int64, device=dev)
    dev.take(dd.View(s_dst, 0, (), ()), alias_buf, p0._operand())
    check.equal(dev.download(s_dst), [30.0], label="0-D take")

    v0 = dd.tensor(7.5, dtype=dd.float32, device=dev)
    p0_dst = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float32)
    dev.put(p0_dst, p0._operand(), v0._operand())
    check.equal(dev.download(p0_dst), [1.0, 2.0, 7.5, 4.0], label="0-D put")
    dev.put_add(p0_dst, p0._operand(), v0._operand())
    check.equal(dev.download(p0_dst), [1.0, 2.0, 15.0, 4.0], label="0-D put_add")

    dev.reset_stats()
    emp_pos = dd.zeros((0,), dtype=dd.int64, device=dev)
    emp_val = dd.zeros((0,), dtype=dd.float32, device=dev)
    dev.take(emp_val._operand(), alias_buf, emp_pos._operand())
    dev.put(alias_buf, emp_pos._operand(), emp_val._operand())
    dev.put_add(alias_buf, emp_pos._operand(), emp_val._operand())
    check.equal(dev.dispatches, 0, label="empty take/put/put_add must perform 0 dispatches")


@case("full dyad indexing suite (gather, scatter, index_put, index_add, masks) on webgpu", public=True, requires="webgpu")
def dyad_indexing_suite_on_webgpu(ctx):
    dev = dd.device("webgpu")
    rng = random.Random(101)

    mask, tmask = _make_pair(rng, (3, 4), dd.bool, dev)
    _check_torch(mask.nonzero(), tmask.nonzero(), "nonzero")

    for dt in GPU_DTYPES:
        d, t = _make_strided_pair(rng, (3, 4, 2), dt, dev)
        idx0 = dd.tensor([[0, 2], [2, 1]], dtype=dd.int64, device=dev)
        idx1 = dd.tensor([3, 1], dtype=dd.int64, device=dev)
        tidx0 = torch.tensor([[0, 2], [2, 1]], dtype=torch.int64)
        tidx1 = torch.tensor([3, 1], dtype=torch.int64)
        _check_torch(d[idx0, idx1], t[tidx0, tidx1], f"advanced broadcast indexing {dt.name}")
        _check_torch(d.index_select(1, idx1), t.index_select(1, tidx1), f"index_select {dt.name}")

        g_idx = dd.tensor([[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=dd.int64, device=dev)
        tg_idx = torch.tensor([[[0, 1], [1, 0]], [[1, 0], [0, 1]]], dtype=torch.int64)
        _check_torch(d[:2, :2].gather(2, g_idx), t[:2, :2].gather(2, tg_idx), f"gather {dt.name}")

        _check_torch(d[mask], t[tmask], f"boolean mask indexing {dt.name}")

        # scatter_add_ with repeated targets
        sc_d = dd.zeros((3, 4), dtype=dt, device=dev)
        sc_t = torch.zeros((3, 4), dtype=TORCH_DTYPE[dt])
        s_idx = dd.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=dd.int64, device=dev)
        ts_idx = torch.tensor([[0, 0, 2], [1, 1, 1], [3, 0, 3]], dtype=torch.int64)
        sv_d, sv_t = _make_pair(rng, (3, 3), dt, dev)
        sc_d.scatter_add_(1, s_idx, sv_d)
        sc_t.scatter_add_(1, ts_idx, sv_t)
        _check_torch(sc_d, sc_t, f"scatter_add_ {dt.name}")

        # scatter_ with unique indices per row
        us_idx = dd.tensor([[3, 1, 0], [2, 0, 3], [1, 3, 2]], dtype=dd.int64, device=dev)
        tus_idx = torch.tensor([[3, 1, 0], [2, 0, 3], [1, 3, 2]], dtype=torch.int64)
        sc_d.scatter_(1, us_idx, sv_d)
        sc_t.scatter_(1, tus_idx, sv_t)
        _check_torch(sc_d, sc_t, f"scatter_ unique {dt.name}")

        # index_add_ with repeated indices + index_put_ unique
        base_d, base_t = _make_pair(rng, (5, 3), dt, dev)
        rep_idx = dd.tensor([0, 2, 0, 2, 0], dtype=dd.int64, device=dev)
        trep_idx = torch.tensor([0, 2, 0, 2, 0], dtype=torch.int64)
        add_d, add_t = _make_pair(rng, (5, 3), dt, dev)
        base_d.index_add_(0, rep_idx, add_d)
        base_t.index_add_(0, trep_idx, add_t)
        _check_torch(base_d, base_t, f"index_add_ repeated {dt.name}")

        u_idx = dd.tensor([4, 1, 3], dtype=dd.int64, device=dev)
        tu_idx = torch.tensor([4, 1, 3], dtype=torch.int64)
        put_d, put_t = _make_pair(rng, (3, 3), dt, dev)
        base_d[u_idx] = put_d
        base_t[tu_idx] = put_t
        _check_torch(base_d, base_t, f"setitem unique tensor index {dt.name}")


@case("unmodified nabla RNN and GRU training on webgpu plus pipeline cache spy", requires="webgpu")
def unmodified_nabla_rnn_and_gru_on_webgpu(ctx):
    sol = ctx.solution
    dev = dd.device("webgpu")

    # 1. Pipeline cache spy for take, put, put_add
    buf = dev.upload([1.0, 2.0, 3.0, 4.0], dd.float32)
    pos = dd.tensor([0, 1], dtype=dd.int64, device=dev)
    val = dd.tensor([5.0, 6.0], dtype=dd.float32, device=dev)
    dst = dev.allocate(2, dd.float32)
    calls = {"take": 0, "put": 0, "put_add": 0}
    orig_get = dev._get_pipeline
    phase = "take"

    def spy_get(key, source_fn):
        calls[phase] += 1
        return orig_get(key, source_fn)

    dev._get_pipeline = spy_get
    try:
        dev.take(dd.View(dst, 0, (2,), (1,)), buf, pos._operand())
        phase = "put"
        dev.put(buf, pos._operand(), val._operand())
        phase = "put_add"
        dev.put_add(buf, pos._operand(), val._operand())
    finally:
        dev._get_pipeline = orig_get
    check.equal(calls["take"], 1, label="WebGPUDevice.take must obtain its pipeline via _get_pipeline")
    check.equal(calls["put"], 1, label="WebGPUDevice.put must obtain its pipeline via _get_pipeline")
    check.equal(calls["put_add"], 1, label="WebGPUDevice.put_add must obtain its pipeline via _get_pipeline")

    # 2. Second RNN sequence & seed with active gradient clipping (max_grad_norm=1e-5)
    # Compare against independent unmodified nabla on numpy so ignoring max_grad_norm is caught
    seq = [0, 1, 2, 3, 4]
    ref_dev = dd.device("numpy")
    ref_model = nb.RNNLanguageModel(
        5, 4, 6, generator=random.Random(42), dtype=dd.float32, device=ref_dev
    )
    ref_opt = nb.Adam(ref_model.parameters(), lr=0.12)
    ref_tok = dd.tensor([seq[:-1]], dtype=dd.int64, device=ref_dev)
    ref_tgt = dd.tensor([seq[1:]], dtype=dd.int64, device=ref_dev)
    np_losses, _ = nb.train_truncated_bptt(
        ref_model,
        [(ref_tok, ref_tgt)] * 3,
        ref_opt,
        max_grad_norm=1e-5,
        dtype=dd.float32,
        device=ref_dev,
    )
    dev.reset_stats()
    model, gpu_losses = sol.train_rnn_on_device(
        seq,
        vocab_size=5,
        embed_dim=4,
        hidden_dim=6,
        steps=3,
        lr=0.12,
        max_grad_norm=1e-5,
        seed=42,
        device="webgpu",
    )
    check.that(
        all(p.device is dev for p in model.parameters()),
        "every parameter of RNNLanguageModel must reside on webgpu",
    )
    check.that(gpu_losses[0] > 1.5, f"expected initial loss > 1.5, got {gpu_losses[0]:.4f}")
    check.that(gpu_losses[-1] < 1.0, f"expected final clipped loss < 1.0, got {gpu_losses[-1]:.4f}")
    check.that(dev.dispatches > 100, f"expected > 100 GPU dispatches, got {dev.dispatches}")
    for step, (nl, gl) in enumerate(zip(np_losses, gpu_losses)):
        check.that(
            abs(nl - gl) < 1e-4,
            f"RNN step {step}: webgpu ({gl:.6f}) disagrees with numpy ({nl:.6f}); verify max_grad_norm is forwarded",
        )

    # 3. Unmodified nabla GRU language model trains directly on webgpu
    g_seq = [0, 1, 2, 3]
    tokens = dd.tensor([g_seq[:-1]], dtype=dd.int64, device=dev)
    targets = dd.tensor([g_seq[1:]], dtype=dd.int64, device=dev)
    _, gru_losses = nb.train_gated_lm(
        "gru",
        vocab_size=4,
        embed_dim=4,
        hidden_dim=6,
        tokens=tokens,
        targets=targets,
        steps=2,
        lr=0.18,
        generator=random.Random(7),
        dtype=dd.float32,
        device=dev,
    )
    check.that(
        gru_losses[-1] < gru_losses[0] * 0.85,
        f"unmodified nabla GRU on webgpu failed to learn: start={gru_losses[0]:.4f}, end={gru_losses[-1]:.4f}",
    )


@case("random strided take, unique put, and colliding put_add match PyTorch", requires="webgpu")
def random_take_put_add_property(ctx):
    dev = dd.device("webgpu")

    def prop(rng):
        py_rng = random.Random(int(rng.integers(0, 2**31 - 1)))
        dt = py_rng.choice(GPU_DTYPES)
        rows = py_rng.randint(3, 6)
        cols = py_rng.randint(2, 4)
        d, t = _make_strided_pair(py_rng, (rows, cols), dt, dev)
        k = py_rng.randint(4, 10)
        idx_list = [py_rng.randint(0, rows - 1) for _ in range(k)]
        idx_d = dd.tensor(idx_list, dtype=dd.int64, device=dev)
        idx_t = torch.tensor(idx_list, dtype=torch.int64)

        _check_torch(d.index_select(0, idx_d), t.index_select(0, idx_t), f"random take {dt.name}")

        acc_d = dd.zeros((rows, cols), dtype=dt, device=dev)
        acc_t = torch.zeros((rows, cols), dtype=TORCH_DTYPE[dt])
        src_d, src_t = _make_strided_pair(py_rng, (k, cols), dt, dev)
        acc_d.index_add_(0, idx_d, src_d)
        acc_t.index_add_(0, idx_t, src_t)
        _check_torch(acc_d, acc_t, f"random colliding index_add_ {dt.name}")

    check.forall(prop, trials=2)
