"""Tests for kernel-fused-softmax."""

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
_STORAGE_READ_RE = re.compile(r"\bvar\s*<\s*storage\s*,\s*read\s*>\s*([A-Za-z_]\w*)\s*:")
_LOOP_START_RE = re.compile(r"\b(?:for|while)\s*\(|\bloop\s*\{")
_WG_SIZE_RE = re.compile(
    r"@workgroup_size\s*\(\s*([^,)]+?)\s*(?:,\s*([^,)]+?)\s*)?(?:,\s*([^,)]+?)\s*)?,?\s*\)"
)
_CONST_INT_RE = re.compile(
    r"\b(?:const|override)\s+([A-Za-z_]\w*)\s*(?::\s*[ui]32\s*)?=\s*(\d+)[ui]?\s*;"
)


def _array_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _extract_brace_block(code: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx < 0 or open_idx >= len(code) or code[open_idx] != "{":
        return None
    depth = 0
    for i in range(open_idx, len(code)):
        ch = code[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return code[open_idx + 1 : i], i + 1
    return None


def _count_barrier_loops(code: str) -> int:
    count = 0
    pos = 0
    while True:
        m = _LOOP_START_RE.search(code, pos)
        if not m:
            break
        if code[m.end() - 1] == "{":
            brace_idx = m.end() - 1
        else:
            depth = 1
            i = m.end()
            while i < len(code) and depth > 0:
                if code[i] == "(":
                    depth += 1
                elif code[i] == ")":
                    depth -= 1
                i += 1
            brace_idx = code.find("{", i)
        block = _extract_brace_block(code, brace_idx)
        if block is None:
            break
        body, end_idx = block
        if _BARRIER_RE.search(body):
            count += 1
        pos = end_idx
    return count


def _count_input_reads(code: str) -> int | None:
    names = _STORAGE_READ_RE.findall(code)
    if not names:
        return None
    return sum(len(re.findall(rf"\b{re.escape(name)}\s*\[", code)) for name in names)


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


def _torch_softmax(x: np.ndarray) -> np.ndarray:
    return torch.softmax(torch.from_numpy(x), dim=-1).numpy()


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


def _check_softmax_gpu_work(
    gpu_ctx: GuardedWGPU,
    x: np.ndarray,
    expected: np.ndarray,
    label: str,
) -> None:
    rows, cols = x.shape
    _check_uploaded_inputs(gpu_ctx, [x], label)
    nbytes = rows * cols * 4
    check.that(
        len(gpu_ctx.dispatches_log) == 1,
        f"{label}: expected exactly 1 GPU dispatch, got {len(gpu_ctx.dispatches_log)}",
    )
    rec = gpu_ctx.dispatches_log[0]
    total_storage = int(rec["total_storage_bytes"])
    check.that(
        total_storage >= 2 * nbytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {2 * nbytes} bytes "
        "for input and output",
    )
    check.that(
        gpu_ctx.readback_bytes >= nbytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {nbytes} bytes",
    )
    check.that(
        gpu_ctx.last_readback is not None,
        f"{label}: expected output to be read back from GPU memory",
    )
    rb = gpu_ctx.last_readback
    assert rb is not None
    check.allclose(
        rb.reshape(rows, cols),
        expected,
        rtol=1e-5,
        atol=1e-5,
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
        f"{label}: WGSL shader must perform parallel shared-memory reduction using var<workgroup> arrays, "
        "workgroupBarrier(), and workgroup size > 1",
    )
    barrier_loops = _count_barrier_loops(code)
    input_reads = _count_input_reads(code)
    check.that(
        barrier_loops <= 1 and (input_reads is None or input_reads <= 2),
        f"{label}: WGSL shader must use single-pass online softmax reduction "
        f"(at most 1 shared-memory reduction loop and at most 2 global reads of input, "
        f"found {barrier_loops} reduction loops and {input_reads} global input reads)",
    )


@case("worked example (CPU): associative online softmax state merge", public=True)
def worked_example_cpu(ctx):
    # Catches missing_online_rescale on CPU-only runners.
    m1, d1 = ctx.solution.online_softmax_merge(1.0, 1.0, 3.0, 1.0)
    check.allclose(np.array([m1, d1], dtype=np.float32), np.array([3.0, 1.0 + np.exp(-2.0)], dtype=np.float32), rtol=1e-6, atol=1e-6, label="merge((1,1), (3,1))")

    m2, d2 = ctx.solution.online_softmax_merge(10000.0, 2.0, 10001.0, 1.0)
    check.allclose(
        np.array([m2, d2], dtype=np.float32),
        np.array([10001.0, 2.0 * np.exp(-1.0) + 1.0], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
        label="merge((1e4,2), (1e4+1,1))",
    )

    m3, d3 = ctx.solution.online_softmax_merge(float("-inf"), 0.0, -5000.0, 1.0)
    check.equal(m3, -5000.0, label="identity left m")
    check.equal(d3, 1.0, label="identity left d")


@case("online_softmax_merge associativity, identity, and validation", public=True)
def merge_properties_cpu(ctx):
    vals = [2.0, -1.0, 5.0, 5.0, -10.0, 3.5]
    # Left-to-right fold vs binary tree fold must agree.
    state_seq = (float("-inf"), 0.0)
    for v in vals:
        state_seq = ctx.solution.online_softmax_merge(state_seq[0], state_seq[1], v, 1.0)

    left = ctx.solution.online_softmax_merge(vals[0], 1.0, vals[1], 1.0)
    left = ctx.solution.online_softmax_merge(left[0], left[1], vals[2], 1.0)
    right = ctx.solution.online_softmax_merge(vals[3], 1.0, vals[4], 1.0)
    right = ctx.solution.online_softmax_merge(right[0], right[1], vals[5], 1.0)
    state_tree = ctx.solution.online_softmax_merge(left[0], left[1], right[0], right[1])

    check.allclose(
        np.array(state_tree, dtype=np.float32),
        np.array(state_seq, dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
        label="associative merge",
    )

    m_empty, d_empty = ctx.solution.online_softmax_merge(float("-inf"), 0.0, float("-inf"), 0.0)
    check.that(m_empty == float("-inf") and d_empty == 0.0, "merging two empty states must return (-inf, 0.0)")
    check.raises(ValueError, ctx.solution.online_softmax_merge, 1.0, -0.5, 2.0, 1.0, label="negative d_a")
    check.raises(ValueError, ctx.solution.online_softmax_merge, 1.0, 1.0, 2.0, -1.0, label="negative d_b")


@case("worked example (WebGPU): 2x3 fused online softmax in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 1.0]], dtype=np.float32)
    expected = _torch_softmax(x)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.fused_softmax_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"fused_softmax_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.that(got.flags["C_CONTIGUOUS"], "fused_softmax_wgsl: output must be C-contiguous")
        check.shape(got, expected.shape, label="worked example shape")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="worked example softmax")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=2, unit="buffers")
        _check_softmax_gpu_work(gpu_ctx, x, expected, "worked example softmax")


@case("arbitrary row lengths from 1 to 2048 match torch.softmax", requires="webgpu")
def gpu_varied_row_lengths(ctx):
    # Catches truncates_long_rows (N > 256), serial_single_thread_wg, and cpu_numpy_cheat.
    shapes = [
        (3, 1),
        (5, 7),
        (4, 64),
        (4, 255),
        (4, 256),
        (5, 257),
        (6, 513),
        (8, 2048),
    ]
    with GuardedWGPU() as gpu_ctx:
        for rows, cols in shapes:
            x = ctx.randn(rows, cols, scale=4.0)
            expected = _torch_softmax(x)
            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.fused_softmax_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (rows, cols), label=f"shape ({rows}, {cols})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-5, atol=1e-5, label=f"softmax ({rows}, {cols})")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "buffers_allocated", at_most=2, unit="buffers")
            _check_softmax_gpu_work(gpu_ctx, x, expected, f"softmax ({rows}, {cols})")


@case("extreme logits (+-1e4 and uniform -1e4 rows) stay finite and accurate", requires="webgpu")
def gpu_extreme_logits(ctx):
    # Catches missing_max_subtraction and NaN on all-negative / large-shift rows.
    x = np.array(
        [
            [10000.0, 10001.0, 10002.0, 9999.0],
            [-10000.0, -10000.0, -10000.0, -10000.0],
            [-10000.0, 0.0, 10000.0, -5000.0],
            [-10002.0, -10001.0, -10000.0, -10003.0],
        ],
        dtype=np.float32,
    )
    expected = _torch_softmax(x)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.fused_softmax_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.finite(got, label="extreme logits softmax")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="extreme logits softmax")
        _check_softmax_gpu_work(gpu_ctx, x, expected, "extreme logits softmax")

    # Long row (N=513) shifted by +1e4 and -1e4.
    long_x = np.vstack(
        [
            ctx.randn(1, 513, scale=2.0) + np.float32(1e4),
            np.full((1, 513), -1e4, dtype=np.float32),
        ]
    )
    long_expected = _torch_softmax(long_x)
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        long_got = ctx.solution.fused_softmax_wgsl(long_x.copy(), ctx=gpu_ctx)
        check_guard()
        check.finite(long_got, label="long extreme logits")
        check.allclose(long_got, long_expected, rtol=1e-5, atol=1e-5, label="long extreme logits")
        _check_softmax_gpu_work(gpu_ctx, long_x, long_expected, "long extreme logits")


@case("single dispatch, single readback, and zero intermediate global buffers on 64x1024", requires="webgpu")
def gpu_single_dispatch_zero_scratch_cost(ctx):
    # Catches two_dispatch_scratch_buffer, serial_single_thread_wg, and cpu_numpy_cheat.
    x = ctx.randn(64, 1024, scale=3.0)
    expected = _torch_softmax(x)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.fused_softmax_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="softmax (64, 1024)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=2, unit="buffers")
        check.cost(gpu_ctx.counters, "bytes_allocated", at_most=2 * x.nbytes, unit="bytes")
        _check_softmax_gpu_work(gpu_ctx, x, expected, "softmax (64, 1024)")


@case("empty inputs and rank validation in fused_softmax_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_rows = ctx.solution.fused_softmax_wgsl(np.empty((0, 16), dtype=np.float32), ctx=gpu_ctx)
        e_cols = ctx.solution.fused_softmax_wgsl(np.empty((4, 0), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e_rows, (0, 16), label="empty rows")
        check.shape(e_cols, (4, 0), label="empty cols")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.fused_softmax_wgsl,
        np.ones(16, dtype=np.float32),
        label="1-D input",
    )
