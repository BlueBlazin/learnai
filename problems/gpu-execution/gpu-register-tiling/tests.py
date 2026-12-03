"""Tests for gpu-register-tiling."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, compare_kernels

_VEC4_F32_RE = re.compile(r"\bvec4\s*<\s*f32\s*>|\bvec4f\b")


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


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {
        "reset_counters",
        "fresh_counters",
        "dispatches_log",
        "readback_bytes",
    }

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self.dispatches_log: list[dict[str, object]] = []
        self.readback_bytes: int = 0

    def reset_counters(self) -> None:
        super().reset_counters()
        self.dispatches_log.clear()
        self.readback_bytes = 0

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
        return super().read(buf)


def _check_vec4_gpu_work(gpu_ctx: GuardedWGPU, n: int, label: str) -> None:
    expected_out = n * 4
    expected_total_storage = 4 * expected_out  # a, x, bias, out
    check.that(
        len(gpu_ctx.dispatches_log) >= 1,
        f"{label}: expected at least 1 GPU dispatch",
    )
    total_storage = sum(int(d["total_storage_bytes"]) for d in gpu_ctx.dispatches_log)
    check.that(
        total_storage >= expected_total_storage,
        f"{label}: bound {total_storage} storage bytes, expected at least {expected_total_storage} "
        "bytes for a, x, bias, and out",
    )
    check.that(
        gpu_ctx.readback_bytes >= expected_out,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {expected_out} bytes",
    )
    rec = gpu_ctx.dispatches_log[0]
    code = _strip_wgsl_comments(str(rec["wgsl"]))
    check.that(
        bool(_VEC4_F32_RE.search(code)),
        f"{label}: WGSL shader must use vec4<f32> register tiling",
    )
    wg = rec["workgroups"]
    assert isinstance(wg, tuple)
    max_coarsened_wg = (n + 1023) // 1024
    check.that(
        1 <= wg[0] <= max_coarsened_wg,
        f"{label}: expected coarsened workgroups[0] in [1, {max_coarsened_wg}] for n={n} "
        f"(256 threads * 4 elems/thread), got {wg}",
    )


@case("worked example (CPU): coarsened_grid sizing for 4 elements per thread", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.coarsened_grid(0), 0, label="n=0")
    check.equal(ctx.solution.coarsened_grid(1), 1, label="n=1")
    check.equal(ctx.solution.coarsened_grid(1024), 1, label="n=1024")
    check.equal(ctx.solution.coarsened_grid(1025), 2, label="n=1025")
    check.equal(ctx.solution.coarsened_grid(4_194_304), 4096, label="n=4194304")


@case("worked example (WebGPU): fused vec4 AXPY + bias + ReLU with scalar tail", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    a = np.array([2.0, -1.0, 0.5, 3.0, -2.0, 4.0], dtype=np.float32)
    x = np.array([1.0, 4.0, 6.0, -2.0, -3.0, 0.25], dtype=np.float32)
    bias = np.array([-0.5, 1.0, -4.0, 7.0, -1.0, -2.0], dtype=np.float32)
    expected = np.array([1.5, 0.0, 0.0, 1.0, 5.0, 0.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.fused_axpy_bias_relu_vec4(a.copy(), x.copy(), bias.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"fused_axpy_bias_relu_vec4: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="worked example output")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="worked example values")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        _check_vec4_gpu_work(gpu_ctx, a.size, "worked example vec4")


@case("coarsened_grid custom parameters and input validation")
def coarsened_grid_validation(ctx):
    # Catches wrong_coarsened_grid mutant.
    check.equal(ctx.solution.coarsened_grid(2048, block_size=128, elems_per_thread=4), 4, label="2048/(128*4)")
    check.equal(ctx.solution.coarsened_grid(2049, block_size=128, elems_per_thread=4), 5, label="2049/(128*4)")
    check.equal(ctx.solution.coarsened_grid(1000, block_size=64, elems_per_thread=16), 1, label="1000/(64*16)")
    check.equal(ctx.solution.coarsened_grid(1025, block_size=64, elems_per_thread=16), 2, label="1025/(64*16)")

    check.raises(ValueError, ctx.solution.coarsened_grid, -1, label="n < 0")
    check.raises(ValueError, ctx.solution.coarsened_grid, 16, 0, 4, label="block_size=0")
    check.raises(ValueError, ctx.solution.coarsened_grid, 16, 256, 0, label="elems_per_thread=0")


@case("vec4 kernel handles arbitrary non-multiple-of-4 tails and single fused dispatch", requires="webgpu")
def gpu_tails_and_fusion(ctx):
    # Catches drops_scalar_tail, missing_relu, unfused_three_dispatches, scalar-only, dummy-dispatch, and cpu_numpy_cheat.
    for n in (1, 2, 3, 4, 5, 7, 15, 1023, 1024, 1025, 4099, 16_387):
        a = ctx.randn(n, scale=2.0)
        x = ctx.randn(n, scale=2.0)
        bias = ctx.randn(n, scale=1.5)
        expected = np.maximum(a * x + bias, np.float32(0.0)).astype(np.float32)

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got = ctx.solution.fused_axpy_bias_relu_vec4(a.copy(), x.copy(), bias.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got, (n,), label=f"shape n={n}")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-5, atol=1e-5, label=f"fused vec4 n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            _check_vec4_gpu_work(gpu_ctx, n, f"fused vec4 n={n}")


@case("empty arrays and shape validation in fused_axpy_bias_relu_vec4", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        empty = np.empty((0,), dtype=np.float32)
        guard(ctx)
        got = ctx.solution.fused_axpy_bias_relu_vec4(empty, empty, empty, ctx=gpu_ctx)
        check_guard()
        check.shape(got, (0,), label="empty output")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    ones4 = np.ones(4, dtype=np.float32)
    ones5 = np.ones(5, dtype=np.float32)
    check.raises(
        ValueError,
        ctx.solution.fused_axpy_bias_relu_vec4,
        ones4,
        ones5,
        ones4,
        label="mismatched shapes",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_axpy_bias_relu_vec4,
        np.ones((2, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
        np.ones((2, 2), dtype=np.float32),
        label="2-D inputs",
    )


@case("GPU register-tiled vec4 kernel runs within 3x of reference on 4,194,304 floats", requires="webgpu")
def gpu_vec4_speed(ctx):
    # Catches single_workgroup_slow (> 8x slower) and CPU dummy-dispatch cheats on 4M floats.
    n = 4_194_304
    a = ctx.randn(n, scale=1.5)
    x = ctx.randn(n, scale=1.5)
    bias = ctx.randn(n, scale=0.5)
    expected = np.maximum(a * x + bias, np.float32(0.0)).astype(np.float32)

    with GuardedWGPU() as guarded_ctx:
        guard(ctx)
        got = ctx.solution.fused_axpy_bias_relu_vec4(a.copy(), x.copy(), bias.copy(), ctx=guarded_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="4M correctness")
        check.cost(guarded_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        _check_vec4_gpu_work(guarded_ctx, n, "4M speed check")

    with WGPUContext() as gpu_ctx:
        cand_ms, base_ms, ratio = compare_kernels(
            lambda: ctx.solution.fused_axpy_bias_relu_vec4(a, x, bias, ctx=gpu_ctx),
            lambda: ctx.reference.fused_axpy_bias_relu_vec4(a, x, bias, ctx=gpu_ctx),
            warmup=2,
            repeats=5,
            sync_fn=gpu_ctx.sync,
        )
        check.at_most("slowdown", ratio, 3.0, unit="x")
        ctx.metric("candidate_ms", cand_ms, "ms")
        ctx.metric("reference_ms", base_ms, "ms")
