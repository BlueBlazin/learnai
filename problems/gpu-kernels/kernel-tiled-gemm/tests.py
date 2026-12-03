"""Tests for kernel-tiled-gemm."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import torch

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, compare_kernels

_WORKGROUP_ARRAY_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>\s*[A-Za-z_]\w*\s*:\s*array\s*<([^;]+)>")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_CONST_INT_RE = re.compile(
    r"\b(?:const|override)\s+([A-Za-z_]\w*)\s*(?::\s*[ui]32\s*)?=\s*(\d+)[ui]?\s*;"
)


def _array_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _workgroup_array_stats(code: str) -> tuple[int, int]:
    consts = {m.group(1): int(m.group(2)) for m in _CONST_INT_RE.finditer(code)}
    count = 0
    total_floats = 0
    for m in _WORKGROUP_ARRAY_RE.finditer(code):
        count += 1
        spec = m.group(1)
        vec_scale = 4 if ("vec4<f32>" in spec or "vec4f" in spec) else 1
        nums: list[int] = []
        for tok in re.findall(r",\s*([A-Za-z_]\w*|\d+)[ui]?\s*>", spec + ">"):
            if tok.isdigit():
                nums.append(int(tok))
            elif tok in consts:
                nums.append(consts[tok])
        if nums:
            prod = vec_scale
            for v in nums:
                prod *= v
            total_floats += prod
    return count, total_floats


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


def _norm_wg(workgroups: int | Sequence[int]) -> tuple[int, int, int]:
    if isinstance(workgroups, (int, np.integer)):
        return (int(workgroups), 1, 1)
    seq = tuple(int(d) for d in workgroups)
    return (seq[0], seq[1] if len(seq) > 1 else 1, seq[2] if len(seq) > 2 else 1)


def _torch_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()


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

    def __init__(self, device=None, *, retain_buffers: bool = False) -> None:
        super().__init__(device=device)
        self._retain_buffers = retain_buffers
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

    def free(self, buf: WGPUBuffer) -> None:
        if self._retain_buffers:
            return
        super().free(buf)

    def release_retained(self) -> None:
        self._retain_buffers = False
        for buf in list(self._owned_buffers):
            if not buf.freed:
                super().free(buf)
        self._owned_buffers.clear()

    def __exit__(self, *exc: object) -> None:
        self.release_retained()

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
                    "bindings": list(bindings) if self._retain_buffers else [],
                    "entry_point": entry_point,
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


def _check_tiled_gemm_gpu_work(
    gpu_ctx: GuardedWGPU,
    a: np.ndarray,
    b: np.ndarray,
    expected: np.ndarray,
    label: str,
) -> None:
    m, k = a.shape
    _, n = b.shape
    _check_uploaded_inputs(gpu_ctx, [a, b], label)
    check.cost(gpu_ctx.counters, "buffers_allocated", at_most=3, unit="buffers")
    check.that(
        len(gpu_ctx.dispatches_log) == 1,
        f"{label}: expected exactly 1 GPU dispatch, got {len(gpu_ctx.dispatches_log)}",
    )
    rec = gpu_ctx.dispatches_log[0]
    min_storage = (m * k + k * n + m * n) * 4
    total_storage = int(rec["total_storage_bytes"])
    check.that(
        total_storage >= min_storage,
        f"{label}: bound {total_storage} storage bytes, expected at least {min_storage} bytes "
        "for A, B, and C",
    )
    out_bytes = m * n * 4
    check.that(
        gpu_ctx.readback_bytes >= out_bytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {out_bytes} bytes",
    )
    check.that(
        gpu_ctx.last_readback is not None,
        f"{label}: expected output to be read back from GPU memory",
    )
    rb = gpu_ctx.last_readback
    assert rb is not None
    if rb.ndim == 2 and rb.shape[0] >= m and rb.shape[1] >= n:
        rb_view = rb[:m, :n]
    else:
        rb_view = rb.reshape(-1)[: m * n].reshape(m, n)
    check.allclose(rb_view, expected, rtol=1e-4, atol=1e-4, label=f"{label} GPU readback")

    code = _strip_wgsl_comments(str(rec["wgsl"]))
    num_arrays, total_smem_floats = _workgroup_array_stats(code)
    n_barriers = len(_BARRIER_RE.findall(code))
    check.that(
        (num_arrays >= 2 or total_smem_floats >= 256) and n_barriers >= 2,
        f"{label}: WGSL shader must stage tiles in var<workgroup> arrays (at least 2 arrays "
        f"or >= 256 floats) with at least 2 workgroupBarrier() calls "
        f"(found {num_arrays} arrays, {total_smem_floats} floats, {n_barriers} barriers)",
    )
    expected_wg = ((n + 15) // 16, (m + 15) // 16)
    wg = rec["workgroups"]
    assert isinstance(wg, tuple)
    check.equal(
        wg[:2],
        expected_wg,
        label=f"{label} workgroups (wg_x=ceil(N/16), wg_y=ceil(M/16))",
    )


def _make_preuploaded_batch_runner(gpu_ctx: GuardedWGPU, rec: dict[str, object], iters: int):
    dev = gpu_ctx._ensure_device()
    wgsl = str(rec["wgsl"])
    entry_point = str(rec["entry_point"])
    bindings = rec["bindings"]
    wg = rec["workgroups"]
    assert isinstance(bindings, list)
    assert isinstance(wg, tuple)
    pipeline = gpu_ctx.compile(wgsl, entry_point=entry_point)
    bind_group, _temp = gpu_ctx._build_bind_group(pipeline, bindings)
    gx, gy, gz = wg

    def run() -> None:
        encoder = dev.create_command_encoder()
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        for _ in range(iters):
            pass_enc.dispatch_workgroups(gx, gy, gz)
        pass_enc.end()
        dev.queue.submit([encoder.finish()])
        gpu_ctx.sync()

    return run


@case("worked example (CPU): 2-D tiled workgroup grid geometry", public=True)
def worked_example_cpu(ctx):
    # Catches swapped_grid_axes on non-square outputs.
    check.equal(ctx.solution.tiled_gemm_grid(0, 16), (0, 0, 1), label="(0, 16)")
    check.equal(ctx.solution.tiled_gemm_grid(2, 4), (1, 1, 1), label="(2, 4)")
    check.equal(ctx.solution.tiled_gemm_grid(17, 35), (3, 2, 1), label="(17, 35)")
    check.equal(ctx.solution.tiled_gemm_grid(65, 129), (9, 5, 1), label="(65, 129)")
    check.equal(ctx.solution.tiled_gemm_grid(512, 256), (16, 32, 1), label="(512, 256)")


@case("tiled_gemm_grid custom tile size and bounds validation", public=True)
def grid_validation_cpu(ctx):
    check.equal(ctx.solution.tiled_gemm_grid(33, 65, tile=32), (3, 2, 1), label="(33, 65, tile=32)")
    check.equal(ctx.solution.tiled_gemm_grid(16, 0, tile=16), (0, 0, 1), label="(16, 0)")
    check.raises(ValueError, ctx.solution.tiled_gemm_grid, -1, 16, label="m < 0")
    check.raises(ValueError, ctx.solution.tiled_gemm_grid, 16, -1, label="n < 0")
    check.raises(ValueError, ctx.solution.tiled_gemm_grid, 16, 16, 0, label="tile <= 0")


@case("worked example (WebGPU): 2x3 by 3x4 tiled GEMM in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array(
        [[1.0, 0.0, 2.0, -1.0], [0.0, 1.0, 1.0, 2.0], [2.0, -1.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    expected = np.array([[7.0, -1.0, 4.0, 6.0], [16.0, -1.0, 13.0, 12.0]], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.tiled_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"tiled_gemm_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.that(got.flags["C_CONTIGUOUS"], "tiled_gemm_wgsl: output must be C-contiguous")
        check.shape(got, expected.shape, label="worked example C")
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="worked example GEMM")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_tiled_gemm_gpu_work(gpu_ctx, a, b, expected, "worked example GEMM")


@case("non-multiple rectangular shapes match torch.matmul", requires="webgpu")
def gpu_non_multiple_shapes(ctx):
    # Catches unmasked_oob_tile_load, missing_k_tail_tile, and swapped_grid_axes.
    shapes = [
        (1, 1, 1),
        (1, 33, 1),
        (17, 23, 35),
        (32, 17, 16),
        (65, 73, 129),
        (128, 64, 96),
        (256, 256, 256),
    ]
    with GuardedWGPU() as gpu_ctx:
        for m, k, n in shapes:
            a = ctx.randn(m, k, scale=0.5)
            b = ctx.randn(k, n, scale=0.5)
            expected = _torch_matmul(a, b)
            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.tiled_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (m, n), label=f"shape ({m}, {k}, {n})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.that(got.flags["C_CONTIGUOUS"], f"GEMM ({m}, {k}, {n}): output must be C-contiguous")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"GEMM ({m}, {k}, {n})")
            _check_tiled_gemm_gpu_work(gpu_ctx, a, b, expected, f"GEMM ({m}, {k}, {n})")


@case("single GPU dispatch and readback on 65x73x129 GEMM", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches naive_no_smem, cpu_numpy_cheat, and multi-dispatch implementations.
    a = ctx.randn(65, 73, scale=0.5)
    b = ctx.randn(73, 129, scale=0.5)
    expected = _torch_matmul(a, b)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.tiled_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="GEMM (65, 73, 129)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_tiled_gemm_gpu_work(gpu_ctx, a, b, expected, "GEMM (65, 73, 129)")


@case("empty matrices and dimension validation in tiled_gemm_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_m = ctx.solution.tiled_gemm_wgsl(
            np.empty((0, 8), dtype=np.float32),
            np.empty((8, 4), dtype=np.float32),
            ctx=gpu_ctx,
        )
        e_n = ctx.solution.tiled_gemm_wgsl(
            np.empty((4, 8), dtype=np.float32),
            np.empty((8, 0), dtype=np.float32),
            ctx=gpu_ctx,
        )
        e_k = ctx.solution.tiled_gemm_wgsl(
            np.empty((3, 0), dtype=np.float32),
            np.empty((0, 5), dtype=np.float32),
            ctx=gpu_ctx,
        )
        check_guard()
        check.shape(e_m, (0, 4), label="M=0")
        check.shape(e_n, (4, 0), label="N=0")
        check.allclose(e_k, np.zeros((3, 5), dtype=np.float32), label="K=0")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.tiled_gemm_wgsl,
        np.ones((3, 4), dtype=np.float32),
        np.ones((5, 2), dtype=np.float32),
        label="mismatched inner K",
    )
    check.raises(
        ValueError,
        ctx.solution.tiled_gemm_wgsl,
        np.ones(8, dtype=np.float32),
        np.ones((8, 2), dtype=np.float32),
        label="1-D input",
    )


@case("GPU tiled GEMM runs within 2.5x of reference on pre-uploaded 512x512x512", requires="webgpu")
def gpu_tiled_gemm_speed(ctx):
    # Catches underparallel_slow (~4.2x slower) while avoiding host transfer noise.
    n = 512
    a = ctx.randn(n, n, scale=0.25)
    b = ctx.randn(n, n, scale=0.25)
    expected = _torch_matmul(a, b)

    with GuardedWGPU(retain_buffers=True) as sol_ctx, GuardedWGPU(retain_buffers=True) as ref_ctx:
        guard(ctx)
        got = ctx.solution.tiled_gemm_wgsl(a.copy(), b.copy(), ctx=sol_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="512x512 correctness")
        _check_tiled_gemm_gpu_work(sol_ctx, a, b, expected, "512x512 speed check")

        ctx.reference.tiled_gemm_wgsl(a.copy(), b.copy(), ctx=ref_ctx)

        iters = 3
        cand_run = _make_preuploaded_batch_runner(sol_ctx, sol_ctx.dispatches_log[0], iters)
        ref_run = _make_preuploaded_batch_runner(ref_ctx, ref_ctx.dispatches_log[0], iters)
        cand_ms, base_ms, ratio = compare_kernels(cand_run, ref_run, warmup=2, repeats=5)
        check.at_most("slowdown", ratio, 2.5, unit="x")
        ctx.metric("candidate_ms", cand_ms / iters, "ms")
        ctx.metric("reference_ms", base_ms / iters, "ms")
