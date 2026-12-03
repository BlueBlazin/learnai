"""Tests for kernel-register-gemm."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np
import torch

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, compare_kernels

_WORKGROUP_ARRAY_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>\s*[A-Za-z_]\w*\s*:\s*array\s*<")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_STORAGE_VEC4_RE = re.compile(
    r"\bvar\s*<\s*storage\b[^>]*>\s*[A-Za-z_]\w*\s*:\s*array\s*<\s*(?:vec4\s*<\s*f32\s*>|vec4f)\s*>"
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


def _check_reg_gemm_gpu_work(
    gpu_ctx: GuardedWGPU,
    a: np.ndarray,
    b: np.ndarray,
    expected: np.ndarray,
    label: str,
    *,
    require_vec4: bool = True,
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
    check.that(
        bool(_WORKGROUP_ARRAY_RE.search(code)) and len(_BARRIER_RE.findall(code)) >= 2,
        f"{label}: WGSL shader must stage tiles in var<workgroup> arrays with at least 2 workgroupBarrier() calls",
    )
    if require_vec4:
        check.that(
            bool(_STORAGE_VEC4_RE.search(code)),
            f"{label}: aligned WGSL shader must declare at least one var<storage> binding as array<vec4<f32>> (or array<vec4f>)",
        )
    expected_wg = ((n + 63) // 64, (m + 63) // 64)
    wg = rec["workgroups"]
    assert isinstance(wg, tuple)
    check.equal(
        wg[:2],
        expected_wg,
        label=f"{label} workgroups (wg_x=ceil(N/64), wg_y=ceil(M/64))",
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


@case("worked example (CPU): 64x64 register-blocked workgroup grid geometry", public=True)
def worked_example_cpu(ctx):
    # Catches wrong_grid_tile_16 on CPU-only runners.
    check.equal(ctx.solution.reg_gemm_grid(0, 64), (0, 0, 1), label="(0, 64)")
    check.equal(ctx.solution.reg_gemm_grid(4, 4), (1, 1, 1), label="(4, 4)")
    check.equal(ctx.solution.reg_gemm_grid(65, 195), (4, 2, 1), label="(65, 195)")
    check.equal(ctx.solution.reg_gemm_grid(1024, 512), (8, 16, 1), label="(1024, 512)")


@case("reg_gemm_grid custom tile dimensions and bounds validation", public=True)
def grid_validation_cpu(ctx):
    check.equal(ctx.solution.reg_gemm_grid(130, 195, bm=32, bn=64), (4, 5, 1), label="(130, 195, 32, 64)")
    check.equal(ctx.solution.reg_gemm_grid(64, 0), (0, 0, 1), label="(64, 0)")
    check.raises(ValueError, ctx.solution.reg_gemm_grid, -1, 64, label="m < 0")
    check.raises(ValueError, ctx.solution.reg_gemm_grid, 64, -1, label="n < 0")
    check.raises(ValueError, ctx.solution.reg_gemm_grid, 64, 64, 0, 64, label="bm <= 0")
    check.raises(ValueError, ctx.solution.reg_gemm_grid, 64, 64, 64, 0, label="bn <= 0")


@case("worked example (WebGPU): 4x4 by 4x4 register-blocked GEMM in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    a = np.array(
        [
            [1.0, 2.0, 0.0, -1.0],
            [0.0, 1.0, 3.0, 2.0],
            [2.0, -1.0, 1.0, 0.0],
            [-1.0, 0.0, 2.0, 1.0],
        ],
        dtype=np.float32,
    )
    b = np.array(
        [
            [2.0, 0.0, 1.0, -1.0],
            [1.0, 3.0, 0.0, 2.0],
            [0.0, -1.0, 2.0, 1.0],
            [1.0, 1.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    expected = np.array(
        [
            [3.0, 5.0, 2.0, 3.0],
            [3.0, 2.0, 4.0, 5.0],
            [3.0, -4.0, 4.0, -3.0],
            [-1.0, -1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.register_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"register_gemm_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.that(got.flags["C_CONTIGUOUS"], "register_gemm_wgsl: output must be C-contiguous")
        check.shape(got, expected.shape, label="worked example C")
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="worked example GEMM")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_reg_gemm_gpu_work(gpu_ctx, a, b, expected, "worked example GEMM")


@case("aligned shapes match torch.matmul with 64x64 register-blocked grid and vec4", requires="webgpu")
def gpu_aligned_shapes(ctx):
    # Catches tiled_16x16_no_regblock and cpu_numpy_cheat.
    for m, k, n in [(64, 64, 64), (128, 64, 192), (256, 256, 256), (512, 256, 512)]:
        a = ctx.randn(m, k, scale=0.25)
        b = ctx.randn(k, n, scale=0.25)
        expected = _torch_matmul(a, b)
        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got = ctx.solution.register_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (m, n), label=f"aligned ({m}, {k}, {n})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"aligned ({m}, {k}, {n})")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            _check_reg_gemm_gpu_work(gpu_ctx, a, b, expected, f"aligned ({m}, {k}, {n})")


@case("non-multiple unaligned shapes match torch.matmul cleanly", requires="webgpu")
def gpu_non_multiple_shapes(ctx):
    # Catches missing_oob_write_guard and unmasked_oob_tile_load.
    for m, k, n in [(1, 1, 1), (17, 23, 35), (65, 35, 70), (130, 50, 195)]:
        a = ctx.randn(m, k, scale=0.3)
        b = ctx.randn(k, n, scale=0.3)
        expected = _torch_matmul(a, b)
        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got = ctx.solution.register_gemm_wgsl(a.copy(), b.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (m, n), label=f"unaligned ({m}, {k}, {n})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"unaligned ({m}, {k}, {n})")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            _check_reg_gemm_gpu_work(
                gpu_ctx, a, b, expected, f"unaligned ({m}, {k}, {n})", require_vec4=False
            )


@case("empty matrices and dimension validation in register_gemm_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_m = ctx.solution.register_gemm_wgsl(
            np.empty((0, 8), dtype=np.float32),
            np.empty((8, 4), dtype=np.float32),
            ctx=gpu_ctx,
        )
        e_n = ctx.solution.register_gemm_wgsl(
            np.empty((4, 8), dtype=np.float32),
            np.empty((8, 0), dtype=np.float32),
            ctx=gpu_ctx,
        )
        e_k = ctx.solution.register_gemm_wgsl(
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
        ctx.solution.register_gemm_wgsl,
        np.ones((3, 4), dtype=np.float32),
        np.ones((5, 2), dtype=np.float32),
        label="mismatched inner K",
    )
    check.raises(
        ValueError,
        ctx.solution.register_gemm_wgsl,
        np.ones(8, dtype=np.float32),
        np.ones((8, 2), dtype=np.float32),
        label="1-D input",
    )


@case("GPU 2-D register-blocked GEMM runs within 3x of reference on 1024x1024x1024", requires="webgpu")
def gpu_register_gemm_speed(ctx):
    # Catches serial_64x64_slow (~8x slower) and tiled_16x16_no_regblock (~7.9x slower) on 1024^3.
    n = 1024
    a = ctx.randn(n, n, scale=0.2)
    b = ctx.randn(n, n, scale=0.2)
    expected = _torch_matmul(a, b)

    with GuardedWGPU(retain_buffers=True) as sol_ctx, GuardedWGPU(retain_buffers=True) as ref_ctx:
        guard(ctx)
        got = ctx.solution.register_gemm_wgsl(a.copy(), b.copy(), ctx=sol_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="1024x1024 correctness")
        _check_reg_gemm_gpu_work(sol_ctx, a, b, expected, "1024x1024 speed check")

        ctx.reference.register_gemm_wgsl(a.copy(), b.copy(), ctx=ref_ctx)

        iters = 3
        cand_run = _make_preuploaded_batch_runner(sol_ctx, sol_ctx.dispatches_log[0], iters)
        ref_run = _make_preuploaded_batch_runner(ref_ctx, ref_ctx.dispatches_log[0], iters)
        cand_ms, base_ms, ratio = compare_kernels(cand_run, ref_run, warmup=2, repeats=5)
        check.at_most("slowdown", ratio, 3.0, unit="x")
        ctx.metric("candidate_ms", cand_ms / iters, "ms")
        ctx.metric("reference_ms", base_ms / iters, "ms")
