"""Tests for kernel-quantized-gemv."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import torch

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext

_WORKGROUP_ARRAY_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>\s*[A-Za-z_]\w*\s*:\s*array\s*<")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_WG_SIZE_RE = re.compile(
    r"@workgroup_size\s*\(\s*([^,)]+?)\s*(?:,\s*([^,)]+?)\s*)?(?:,\s*([^,)]+?)\s*)?,?\s*\)"
)
_CONST_INT_RE = re.compile(
    r"\b(?:const|override)\s+([A-Za-z_]\w*)\s*(?::\s*[ui]32\s*)?=\s*(\d+)[ui]?\s*;"
)


def _array_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _strip_wgsl_comments(wgsl: str) -> str:
    out: list[str] = []
    i = 0
    n = len(wgsl)
    depth = 0
    while i < n:
        if depth == 0 and wgsl[i : i + 2] == "//":
            nl = wgsl.find("\n", i + 2)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
        elif wgsl[i : i + 2] == "/*":
            depth += 1
            i += 2
        elif depth > 0 and wgsl[i : i + 2] == "*/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(wgsl[i])
            i += 1
    return "".join(out)


def _wgsl_workgroup_threads(code: str) -> int | None:
    consts = {m.group(1): int(m.group(2)) for m in _CONST_INT_RE.finditer(code)}
    m = _WG_SIZE_RE.search(code)
    if not m:
        return None
    dims: list[int] = []
    for raw in m.groups():
        if raw is None:
            dims.append(1)
            continue
        stripped = raw.strip()
        tok = stripped.rstrip("ui")
        if tok.isdigit():
            dims.append(int(tok))
        elif stripped in consts:
            dims.append(consts[stripped])
        else:
            return None
    return dims[0] * dims[1] * dims[2]


def _norm_wg(workgroups: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(workgroups, (int, np.integer)):
        return (int(workgroups), 1, 1)
    seq = tuple(int(d) for d in workgroups)
    return (seq[0], seq[1] if len(seq) > 1 else 1, seq[2] if len(seq) > 2 else 1)


def _torch_quantized_gemv(
    x: np.ndarray,
    w_q: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int,
) -> np.ndarray:
    w_deq = (
        w_q.astype(np.float32) * np.repeat(scales, group_size, axis=1)
        + np.repeat(biases, group_size, axis=1)
    )
    return (torch.from_numpy(w_deq) @ torch.from_numpy(x)).numpy()


def _pack_ref(w_q: np.ndarray) -> np.ndarray:
    n, k = w_q.shape
    reshaped = w_q.astype(np.uint32).reshape(n, k // 8, 8)
    packed = np.zeros((n, k // 8), dtype=np.uint32)
    for i in range(8):
        packed |= reshaped[:, :, i] << np.uint32(4 * i)
    return packed


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {
        "reset_counters",
        "fresh_counters",
        "dispatches_log",
        "readback_bytes",
        "last_readback",
        "uploaded_digests",
    }

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self.dispatches_log: list[dict[str, object]] = []
        self.readback_bytes: int = 0
        self.last_readback: np.ndarray | None = None
        self.uploaded_digests: list[str] = []

    def reset_counters(self) -> None:
        super().reset_counters()
        self.dispatches_log.clear()
        self.readback_bytes = 0
        self.last_readback = None
        self.uploaded_digests.clear()

    def upload(self, arr, *, usage: int | None = None) -> WGPUBuffer:
        np_arr = np.ascontiguousarray(np.asarray(arr))
        self.uploaded_digests.append(_array_digest(np_arr))
        return super().upload(np_arr, usage=usage)

    def dispatch(
        self,
        wgsl: str,
        bindings,
        workgroups,
        *,
        entry_point: str = "main",
    ) -> None:
        dims = _norm_wg(workgroups)
        storage_sizes = [int(b.nbytes) for b in bindings if isinstance(b, WGPUBuffer)]
        super().dispatch(wgsl, bindings, workgroups, entry_point=entry_point)
        if all(d > 0 for d in dims):
            self.dispatches_log.append(
                {
                    "wgsl": wgsl,
                    "workgroups": dims,
                    "storage_bytes": storage_sizes,
                    "total_storage_bytes": sum(storage_sizes),
                }
            )

    def read(self, buf: WGPUBuffer) -> np.ndarray:
        self.readback_bytes += int(buf.nbytes)
        arr = super().read(buf)
        self.last_readback = arr
        return arr


def _check_uploaded_inputs(
    gpu_ctx: GuardedWGPU,
    inputs: Sequence[np.ndarray],
    label: str,
) -> None:
    allowed = {_array_digest(arr) for arr in inputs}
    uploaded = gpu_ctx.uploaded_digests
    check.that(bool(uploaded), f"{label}: expected test inputs to be uploaded to GPU memory")
    foreign = [d for d in uploaded if d not in allowed]
    check.that(
        not foreign,
        f"{label}: uploaded {len(foreign)} buffer(s) not matching any test input "
        "(CPU-precomputed results cannot be uploaded to GPU)",
    )
    missing = [d for d in allowed if d not in uploaded]
    check.that(
        not missing,
        f"{label}: {len(missing)} test input buffer(s) were not uploaded to GPU memory",
    )


def _check_gemv_gpu_work(
    gpu_ctx: GuardedWGPU,
    inputs: Sequence[np.ndarray],
    min_storage_bytes: int,
    n_out: int,
    expected: np.ndarray,
    label: str,
) -> None:
    _check_uploaded_inputs(gpu_ctx, inputs, label)
    check.that(
        len(gpu_ctx.dispatches_log) == 1,
        f"{label}: expected exactly 1 GPU dispatch, got {len(gpu_ctx.dispatches_log)}",
    )
    rec = gpu_ctx.dispatches_log[0]
    total_storage = int(rec["total_storage_bytes"])
    check.that(
        total_storage >= min_storage_bytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {min_storage_bytes} bytes",
    )
    check.that(
        gpu_ctx.readback_bytes >= n_out * 4,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {n_out * 4} bytes",
    )
    check.that(
        gpu_ctx.last_readback is not None,
        f"{label}: expected output vector to be read back from GPU memory",
    )
    rb = gpu_ctx.last_readback
    assert rb is not None
    check.allclose(
        rb.reshape(n_out),
        expected,
        rtol=1e-4,
        atol=5e-4,
        label=f"{label} GPU readback",
    )

    code = _strip_wgsl_comments(str(rec["wgsl"]))
    threads = _wgsl_workgroup_threads(code)
    check.that(
        bool(
            _WORKGROUP_ARRAY_RE.search(code)
            and _BARRIER_RE.search(code)
            and (threads is None or threads > 1)
        ),
        f"{label}: WGSL shader must reduce along K in var<workgroup> arrays using workgroupBarrier() and workgroup size > 1",
    )


@case("worked example (CPU): little-endian 4-bit nibble packing into uint32", public=True)
def worked_example_cpu(ctx):
    # Catches wrong_pack_nibble_order on CPU-only CI runners.
    w_q = np.array(
        [
            [3, 14, 0, 9, 5, 12, 1, 6, 15, 2, 8, 4, 11, 7, 13, 10],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        ],
        dtype=np.uint8,
    )
    expected = np.array(
        [
            [0x61C590E3, 0xAD7B482F],
            [0x76543210, 0xFEDCBA98],
        ],
        dtype=np.uint32,
    )
    got = ctx.solution.pack_int4_weights(w_q.copy())
    check.that(isinstance(got, np.ndarray), "pack_int4_weights must return np.ndarray")
    check.that(got.dtype == np.uint32, f"expected uint32, got {got.dtype}")
    check.that(got.flags["C_CONTIGUOUS"], "packed output must be C-contiguous")
    check.equal(got, expected, label="packed int4 words")


@case("pack_int4_weights edge cases, bit-31 codes, and validation", public=True)
def pack_validation_cpu(ctx):
    # Bit 31 set (codes >= 8 in nibble 7), empty matrices, and invalid shapes/values.
    w_hi = np.full((3, 16), 15, dtype=np.uint8)
    check.equal(
        ctx.solution.pack_int4_weights(w_hi),
        np.full((3, 2), 0xFFFFFFFF, dtype=np.uint32),
        label="all-15 words",
    )
    empty = ctx.solution.pack_int4_weights(np.empty((0, 16), dtype=np.uint8))
    check.shape(empty, (0, 2), label="empty rows")
    check.that(empty.dtype == np.uint32, f"expected uint32, got {empty.dtype}")
    empty_k = ctx.solution.pack_int4_weights(np.empty((3, 0), dtype=np.uint8))
    check.shape(empty_k, (3, 0), label="empty K=0")
    check.that(empty_k.dtype == np.uint32, f"expected uint32 for K=0, got {empty_k.dtype}")

    check.raises(
        ValueError,
        ctx.solution.pack_int4_weights,
        np.zeros((2, 10), dtype=np.uint8),
        label="K not multiple of 8",
    )
    check.raises(
        ValueError,
        ctx.solution.pack_int4_weights,
        np.array([[0, 1, 2, 3, 4, 5, 6, 16]], dtype=np.uint8),
        label="code > 15",
    )
    check.raises(
        ValueError,
        ctx.solution.pack_int4_weights,
        np.array([[-1, 0, 1, 2, 3, 4, 5, 6]], dtype=np.int32),
        label="negative code < 0",
    )
    check.raises(
        ValueError,
        ctx.solution.pack_int4_weights,
        np.zeros((2, 8), dtype=np.float32),
        label="float dtype",
    )
    check.raises(
        ValueError,
        ctx.solution.pack_int4_weights,
        np.zeros(8, dtype=np.uint8),
        label="1-D input",
    )


@case("worked example (WebGPU): 2x16 group_size=8 quantized GEMV", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    w_q = np.array(
        [
            [3, 14, 0, 9, 5, 12, 1, 6, 15, 2, 8, 4, 11, 7, 13, 10],
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        ],
        dtype=np.uint8,
    )
    w_packed = _pack_ref(w_q)
    scales = np.array([[0.25, 0.5], [0.1, 0.2]], dtype=np.float32)
    biases = np.array([[-1.0, -2.0], [-0.5, -1.5]], dtype=np.float32)
    x = np.arange(1, 17, dtype=np.float32) * np.float32(0.25)
    expected = _torch_quantized_gemv(x, w_q, scales, biases, group_size=8)
    min_bytes = x.nbytes + w_packed.nbytes + scales.nbytes + biases.nbytes + expected.nbytes

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.quantized_gemv_wgsl(
            x.copy(),
            w_packed.copy(),
            scales.copy(),
            biases.copy(),
            group_size=8,
            ctx=gpu_ctx,
        )
        check_guard()
        check.that(isinstance(got, np.ndarray), "quantized_gemv_wgsl must return np.ndarray")
        check.that(got.flags["C_CONTIGUOUS"], "output must be C-contiguous")
        check.shape(got, (2,), label="worked example shape")
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="worked example GEMV")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=5, unit="buffers")
        _check_gemv_gpu_work(gpu_ctx, [x, w_packed, scales, biases], min_bytes, 2, expected, "worked example GEMV")


@case("varied matrix shapes and group sizes (16, 32, 64, 128) including K > 2048", requires="webgpu")
def gpu_varied_shapes_and_groups(ctx):
    # Catches wrong_nibble_order, missing_bias_term, wrong_group_index, and strided-loop truncation (K > 2048).
    configs = [
        (16, 64, 16),
        (37, 256, 32),
        (64, 1024, 64),
        (24, 4096, 128),
    ]
    with GuardedWGPU() as gpu_ctx:
        for n, k, gs in configs:
            w_q = ctx.rng.integers(0, 16, size=(n, k), dtype=np.uint8)
            w_packed = _pack_ref(w_q)
            scales = ctx.uniform(n, k // gs, low=0.05, high=0.5)
            biases = ctx.uniform(n, k // gs, low=-2.0, high=1.0)
            x = ctx.randn(k, scale=1.0)
            expected = _torch_quantized_gemv(x, w_q, scales, biases, group_size=gs)
            min_bytes = x.nbytes + w_packed.nbytes + scales.nbytes + biases.nbytes + expected.nbytes

            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.quantized_gemv_wgsl(
                x.copy(),
                w_packed.copy(),
                scales.copy(),
                biases.copy(),
                group_size=gs,
                ctx=gpu_ctx,
            )
            check_guard()
            check.shape(got, (n,), label=f"GEMV ({n}, {k}, gs={gs})")
            check.allclose(got, expected, rtol=1e-4, atol=5e-4, label=f"GEMV ({n}, {k}, gs={gs})")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "buffers_allocated", at_most=5, unit="buffers")
            _check_gemv_gpu_work(gpu_ctx, [x, w_packed, scales, biases], min_bytes, n, expected, f"GEMV ({n}, {k}, gs={gs})")


@case("single dispatch and zero dequantized float weight buffer on 256x2048", requires="webgpu")
def gpu_no_dequant_buffer_cost(ctx):
    # Catches dequantizes_weight_buffer and cpu_numpy_cheat.
    n, k, gs = 256, 2048, 64
    w_q = ctx.rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    w_packed = _pack_ref(w_q)
    scales = ctx.uniform(n, k // gs, low=0.05, high=0.4)
    biases = ctx.uniform(n, k // gs, low=-1.5, high=1.5)
    x = ctx.randn(k, scale=1.0)
    expected = _torch_quantized_gemv(x, w_q, scales, biases, group_size=gs)

    tight_bytes = x.nbytes + w_packed.nbytes + scales.nbytes + biases.nbytes + expected.nbytes
    fp32_weight_bytes = n * k * 4  # 2,097,152 B vs tight_bytes = 336,896 B

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.quantized_gemv_wgsl(
            x.copy(),
            w_packed.copy(),
            scales.copy(),
            biases.copy(),
            group_size=gs,
            ctx=gpu_ctx,
        )
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=5e-4, label="GEMV (256, 2048)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=5, unit="buffers")
        check.cost(gpu_ctx.counters, "peak_bytes", at_most=tight_bytes, unit="bytes")
        check.that(
            gpu_ctx.counters.peak_bytes < fp32_weight_bytes,
            f"peak GPU bytes ({gpu_ctx.counters.peak_bytes}) must stay strictly below a dequantized FP32 weight matrix ({fp32_weight_bytes})",
        )
        _check_gemv_gpu_work(gpu_ctx, [x, w_packed, scales, biases], tight_bytes, n, expected, "GEMV (256, 2048)")


@case("empty inputs and validation in quantized_gemv_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        y_empty = ctx.solution.quantized_gemv_wgsl(
            np.ones(64, dtype=np.float32),
            np.empty((0, 8), dtype=np.uint32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            group_size=64,
            ctx=gpu_ctx,
        )
        y_zero_k = ctx.solution.quantized_gemv_wgsl(
            np.empty(0, dtype=np.float32),
            np.empty((3, 0), dtype=np.uint32),
            np.empty((3, 0), dtype=np.float32),
            np.empty((3, 0), dtype=np.float32),
            group_size=8,
            ctx=gpu_ctx,
        )
        check_guard()
        check.shape(y_empty, (0,), label="empty N=0")
        check.equal(y_zero_k, np.zeros(3, dtype=np.float32), label="empty K=0")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones((2, 64), dtype=np.float32),
        np.zeros((4, 8), dtype=np.uint32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        64,
        label="2-D x",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(64, dtype=np.float32),
        np.zeros((4, 8), dtype=np.uint32),
        np.ones((4, 2), dtype=np.float32),
        np.zeros((4, 2), dtype=np.float32),
        64,
        label="mismatched scales shape",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(64, dtype=np.float32),
        np.zeros((4, 8), dtype=np.uint32),
        np.ones((4, 4), dtype=np.float32),
        np.zeros((4, 4), dtype=np.float32),
        12,
        label="group_size not multiple of 8",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(64, dtype=np.float32),
        np.zeros((4, 8), dtype=np.int32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        64,
        label="non-uint32 w_packed",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(64, dtype=np.float32),
        np.zeros((4, 8), dtype=np.uint32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        0,
        label="group_size <= 0",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(10, dtype=np.float32),
        np.zeros((4, 1), dtype=np.uint32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        8,
        label="K % 8 != 0",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(64, dtype=np.float32),
        np.zeros((4, 4), dtype=np.uint32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        64,
        label="w_packed.shape[1] * 8 != K",
    )
    check.raises(
        ValueError,
        ctx.solution.quantized_gemv_wgsl,
        np.ones(24, dtype=np.float32),
        np.zeros((4, 3), dtype=np.uint32),
        np.ones((4, 1), dtype=np.float32),
        np.zeros((4, 1), dtype=np.float32),
        16,
        label="K % group_size != 0",
    )
