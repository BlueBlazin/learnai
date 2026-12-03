"""Tests for kernel-flash-attention."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext

_WORKGROUP_ARRAY_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>\s*[A-Za-z_]\w*\s*:\s*array\s*<")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_WG_ID_RE = re.compile(
    r"@builtin\s*\(\s*(?:workgroup_id|global_invocation_id)\s*\)\s*([A-Za-z_]\w*)"
)
_ASSIGN_RE = re.compile(
    r"\b(?:(?:let|var)\s+)?([A-Za-z_]\w*)\s*(?::[^=;\n{}()]+)?(?<![=!<>])=(?!=)\s*([^;]+);"
)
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


def _has_causal_tile_skip(code: str) -> bool:
    wg_derived: set[str] = set(_WG_ID_RE.findall(code))
    if not wg_derived:
        return False
    assigns = _ASSIGN_RE.findall(code)
    for _ in range(4):
        changed = False
        for lhs, rhs in assigns:
            if lhs in wg_derived:
                continue
            rhs_ids = set(re.findall(r"\b[A-Za-z_]\w*\b", rhs))
            if rhs_ids & wg_derived:
                wg_derived.add(lhs)
                changed = True
        if not changed:
            break

    pos = 0
    while True:
        m = _LOOP_START_RE.search(code, pos)
        if not m:
            break
        header = ""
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
            header = code[m.end() : i - 1]
            brace_idx = code.find("{", i)
        block = _extract_brace_block(code, brace_idx)
        if block is None:
            break
        body, end_idx = block
        bar_m = _BARRIER_RE.search(body)
        if bar_m is not None:
            header_ids = set(re.findall(r"\b[A-Za-z_]\w*\b", header))
            if header_ids & wg_derived:
                return True
            pre_barrier = body[: bar_m.start()]
            if re.search(r"\bbreak\s*;", pre_barrier):
                pre_ids = set(re.findall(r"\b[A-Za-z_]\w*\b", pre_barrier))
                if pre_ids & wg_derived:
                    return True
        pos = end_idx
    return False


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


def _torch_sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> np.ndarray:
    tq = torch.from_numpy(q)
    tk = torch.from_numpy(k)
    tv = torch.from_numpy(v)
    sc = float(scale) if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    return F.scaled_dot_product_attention(tq, tk, tv, is_causal=causal, scale=sc).numpy()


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


def _check_flash_gpu_work(
    gpu_ctx: GuardedWGPU,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    expected: np.ndarray,
    label: str,
    *,
    causal: bool = False,
) -> None:
    shape = q.shape
    _check_uploaded_inputs(gpu_ctx, [q, k, v], label)
    nbytes = int(np.prod(shape)) * 4
    check.that(
        len(gpu_ctx.dispatches_log) == 1,
        f"{label}: expected exactly 1 GPU dispatch, got {len(gpu_ctx.dispatches_log)}",
    )
    rec = gpu_ctx.dispatches_log[0]
    total_storage = int(rec["total_storage_bytes"])
    check.that(
        total_storage >= 4 * nbytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {4 * nbytes} bytes for Q, K, V, Out",
    )
    check.that(
        gpu_ctx.readback_bytes >= nbytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {nbytes} bytes",
    )
    check.that(
        gpu_ctx.last_readback is not None,
        f"{label}: expected attention output to be read back from GPU memory",
    )
    rb = gpu_ctx.last_readback
    assert rb is not None
    check.allclose(
        rb.reshape(shape),
        expected,
        rtol=1e-4,
        atol=1e-4,
        label=f"{label} GPU readback",
    )

    code = _strip_wgsl_comments(str(rec["wgsl"]))
    threads = _wgsl_workgroup_threads(code)
    n_barriers = len(_BARRIER_RE.findall(code))
    check.that(
        bool(
            _WORKGROUP_ARRAY_RE.search(code)
            and n_barriers >= 2
            and (threads is None or threads > 1)
        ),
        f"{label}: WGSL shader must stream K/V tiles through var<workgroup> arrays with at least "
        f"2 workgroupBarrier() calls and workgroup size > 1 (found {n_barriers} barriers)",
    )
    if causal:
        check.that(
            _has_causal_tile_skip(code),
            f"{label}: causal WGSL shader must skip strictly upper-triangular K/V tiles "
            "(bound the K/V tile loop by the query tile position instead of iterating all tiles)",
        )


@case("worked example (CPU): causal vs full K/V tile visits", public=True)
def worked_example_cpu(ctx):
    # Catches wrong_causal_tile_count on CPU-only CI runners.
    check.equal(ctx.solution.flash_kv_tile_count(64, 16, 16, True), 10, label="S=64 causal")
    check.equal(ctx.solution.flash_kv_tile_count(64, 16, 16, False), 16, label="S=64 full")
    check.equal(ctx.solution.flash_kv_tile_count(17, 16, 16, True), 3, label="S=17 causal")
    check.equal(ctx.solution.flash_kv_tile_count(35, 16, 8, True), 11, label="S=35 br=16 bc=8 causal")


@case("flash_kv_tile_count edge cases and validation", public=True)
def tile_count_edges_cpu(ctx):
    check.equal(ctx.solution.flash_kv_tile_count(0, 16, 16, True), 0, label="S=0")
    check.equal(ctx.solution.flash_kv_tile_count(1, 16, 16, True), 1, label="S=1")
    check.equal(ctx.solution.flash_kv_tile_count(256, 16, 16, True), 136, label="S=256 causal")
    check.equal(ctx.solution.flash_kv_tile_count(256, 16, 16, False), 256, label="S=256 full")
    check.equal(ctx.solution.flash_kv_tile_count(33, 8, 16, True), 9, label="S=33 br=8 bc=16 causal")
    check.raises(ValueError, ctx.solution.flash_kv_tile_count, -1, 16, 16, label="negative seq_len")
    check.raises(ValueError, ctx.solution.flash_kv_tile_count, 32, 0, 16, label="zero br")
    check.raises(ValueError, ctx.solution.flash_kv_tile_count, 32, 16, -4, label="negative bc")


@case("worked example (WebGPU): 1x1x3x2 full and causal FlashAttention", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    q = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
    k = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
    v = np.array([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        for causal in (False, True):
            expected = _torch_sdpa(q, k, v, causal=causal)
            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.flash_attention_wgsl(q.copy(), k.copy(), v.copy(), causal=causal, ctx=gpu_ctx)
            check_guard()
            check.that(isinstance(got, np.ndarray), "flash_attention_wgsl must return np.ndarray")
            check.that(got.flags["C_CONTIGUOUS"], "output must be C-contiguous")
            check.shape(got, expected.shape, label=f"worked example causal={causal}")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"worked example causal={causal}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "buffers_allocated", at_most=4, unit="buffers")
            _check_flash_gpu_work(gpu_ctx, q, k, v, expected, f"worked example causal={causal}", causal=causal)


@case("multi-tile non-multiple sequence lengths and head dimensions match PyTorch SDPA", requires="webgpu")
def gpu_varied_shapes(ctx):
    # Catches missing_causal_mask, missing_online_rescale, missing_epilogue_divide, and non-multiple bounds bugs.
    shapes = [
        (1, 2, 17, 16),
        (2, 3, 35, 32),
        (2, 2, 64, 64),
        (1, 4, 128, 32),
    ]
    with GuardedWGPU() as gpu_ctx:
        for shape in shapes:
            q = ctx.randn(*shape, scale=1.2)
            k = ctx.randn(*shape, scale=1.2)
            v = ctx.randn(*shape, scale=1.0)
            for causal in (False, True):
                expected = _torch_sdpa(q, k, v, causal=causal)
                gpu_ctx.reset_counters()
                guard(ctx)
                got = ctx.solution.flash_attention_wgsl(q.copy(), k.copy(), v.copy(), causal=causal, ctx=gpu_ctx)
                check_guard()
                check.shape(got, shape, label=f"shape {shape} causal={causal}")
                check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"attn {shape} causal={causal}")
                check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
                check.cost(gpu_ctx.counters, "buffers_allocated", at_most=4, unit="buffers")
                _check_flash_gpu_work(gpu_ctx, q, k, v, expected, f"attn {shape} causal={causal}", causal=causal)


@case("custom scale and growing cross-tile logits stay accurate without overflow", requires="webgpu")
def gpu_custom_scale_and_large_scores(ctx):
    # Strongly catches missing_online_rescale and hardcoded 1/sqrt(D) scale.
    shape = (1, 2, 48, 16)
    q = ctx.randn(*shape, scale=1.5)
    k = ctx.randn(*shape, scale=1.5)
    # Bias later key tiles upward so the running maximum strictly increases across K/V tiles.
    ramp = np.linspace(-2.0, 4.0, 48, dtype=np.float32)[None, None, :, None]
    k = k + ramp
    q = np.abs(q) + np.float32(0.5)
    v = ctx.randn(*shape, scale=1.0)
    custom_scale = 1.0 / 16.0  # Granite-style 1/D scaling

    expected = _torch_sdpa(q, k, v, causal=False, scale=custom_scale)
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.flash_attention_wgsl(
            q.copy(),
            k.copy(),
            v.copy(),
            causal=False,
            scale=custom_scale,
            ctx=gpu_ctx,
        )
        check_guard()
        check.finite(got, label="large cross-tile scores")
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="custom scale cross-tile")
        _check_flash_gpu_work(gpu_ctx, q, k, v, expected, "custom scale cross-tile", causal=False)


@case("zero SxS score allocation and O(B*H*S*D) peak GPU memory at S=256", requires="webgpu")
def gpu_memory_cost_s256(ctx):
    # Catches materializes_score_matrix and cpu_numpy_cheat.
    b, h, s, d = 2, 4, 256, 16
    q = ctx.randn(b, h, s, d, scale=1.0)
    k = ctx.randn(b, h, s, d, scale=1.0)
    v = ctx.randn(b, h, s, d, scale=1.0)
    expected = _torch_sdpa(q, k, v, causal=True)
    score_matrix_bytes = b * h * s * s * 4  # 2,097,152 B vs 4 * q.nbytes = 524,288 B

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.flash_attention_wgsl(q.copy(), k.copy(), v.copy(), causal=True, ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="causal S=256")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=4, unit="buffers")
        check.cost(gpu_ctx.counters, "peak_bytes", at_most=4 * q.nbytes, unit="bytes")
        check.that(
            gpu_ctx.counters.peak_bytes < score_matrix_bytes,
            f"peak GPU bytes ({gpu_ctx.counters.peak_bytes}) must be strictly below an SxS score matrix ({score_matrix_bytes})",
        )
        _check_flash_gpu_work(gpu_ctx, q, k, v, expected, "causal S=256", causal=True)


@case("empty inputs and shape validation", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        for empty_shape, lbl in [
            ((1, 2, 0, 16), "empty S=0"),
            ((0, 2, 8, 16), "empty B=0"),
            ((1, 0, 8, 16), "empty H=0"),
            ((1, 2, 8, 0), "empty D=0"),
        ]:
            empty = ctx.solution.flash_attention_wgsl(
                np.empty(empty_shape, dtype=np.float32),
                np.empty(empty_shape, dtype=np.float32),
                np.empty(empty_shape, dtype=np.float32),
                causal=True,
                ctx=gpu_ctx,
            )
            check.shape(empty, empty_shape, label=lbl)
        check_guard()
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.flash_attention_wgsl,
        np.ones((2, 4, 16), dtype=np.float32),
        np.ones((2, 4, 16), dtype=np.float32),
        np.ones((2, 4, 16), dtype=np.float32),
        label="3-D input",
    )
    check.raises(
        ValueError,
        ctx.solution.flash_attention_wgsl,
        np.ones((1, 1, 8, 80), dtype=np.float32),
        np.ones((1, 1, 8, 80), dtype=np.float32),
        np.ones((1, 1, 8, 80), dtype=np.float32),
        label="D > 64",
    )
    check.raises(
        ValueError,
        ctx.solution.flash_attention_wgsl,
        np.ones((1, 2, 8, 16), dtype=np.float32),
        np.ones((1, 2, 16, 16), dtype=np.float32),
        np.ones((1, 2, 8, 16), dtype=np.float32),
        label="mismatched q/k shapes",
    )
    check.raises(
        ValueError,
        ctx.solution.flash_attention_wgsl,
        np.ones((1, 2, 8, 16), dtype=np.float32),
        np.ones((1, 2, 8, 16), dtype=np.float32),
        np.ones((1, 2, 8, 32), dtype=np.float32),
        label="mismatched q/v shapes",
    )
