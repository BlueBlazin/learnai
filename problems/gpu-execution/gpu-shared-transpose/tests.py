"""Tests for gpu-shared-transpose."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from learnai.judge import case, check
from learnai.kit import BankConflictAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext, compare_kernels

_WORKGROUP_VAR_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")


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


def _check_transpose_gpu_work(gpu_ctx: GuardedWGPU, nbytes: int, label: str) -> None:
    check.that(
        len(gpu_ctx.dispatches_log) >= 1,
        f"{label}: expected at least 1 GPU dispatch",
    )
    total_storage = sum(int(d["total_storage_bytes"]) for d in gpu_ctx.dispatches_log)
    check.that(
        total_storage >= 2 * nbytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {2 * nbytes} bytes "
        "for input and transposed output",
    )
    check.that(
        gpu_ctx.readback_bytes >= nbytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {nbytes} bytes",
    )
    has_shared = False
    for rec in gpu_ctx.dispatches_log:
        code = _strip_wgsl_comments(str(rec["wgsl"]))
        if _WORKGROUP_VAR_RE.search(code) and _BARRIER_RE.search(code):
            has_shared = True
            break
    check.that(
        has_shared,
        f"{label}: WGSL shader must stage tiles through var<workgroup> shared memory with workgroupBarrier()",
    )


@case("worked example (CPU): +1-padded 32x32 tile has 1-way bank conflicts", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.shared_tile_word_index(0, 0, 32), 0, label="(0, 0) in 32x32")
    check.equal(ctx.solution.shared_tile_word_index(1, 0, 32), 33, label="(1, 0) in 32x32")
    check.equal(ctx.solution.shared_tile_word_index(2, 5, 16), 39, label="(2, 5) in 16x16")

    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_row_ways = 0
    for r in range(32):
        words = [ctx.solution.shared_tile_word_index(r, c, 32) for c in range(32)]
        rep = analyzer.analyze_word_indices(words)
        max_row_ways = max(max_row_ways, rep.ways)

    max_col_ways = 0
    for c in range(32):
        words = [ctx.solution.shared_tile_word_index(r, c, 32) for r in range(32)]
        rep = analyzer.analyze_word_indices(words)
        max_col_ways = max(max_col_ways, rep.ways)

    check.equal(max_row_ways, 1, label="32x32 row bank ways")
    check.at_most("column_bank_ways", max_col_ways, 1, unit="ways")


@case("16x16 tile bank conflicts, compactness, and bounds validation", public=True)
def tile_16_and_validation(ctx):
    # Catches unpadded_tile_index on 16x16 too (16*r + c hits 8-way conflicts on 32 banks).
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    seen: set[int] = set()
    for r in range(16):
        for c in range(16):
            idx = ctx.solution.shared_tile_word_index(r, c, 16)
            check.that(
                0 <= idx < 16 * 17,
                f"shared_tile_word_index({r}, {c}, 16)={idx} outside compact [0, 272)",
            )
            seen.add(idx)
    check.equal(len(seen), 256, label="distinct word indices in 16x16 tile")

    for c in range(16):
        words = [ctx.solution.shared_tile_word_index(r, c, 16) for r in range(16)]
        rep = analyzer.analyze_word_indices(words)
        check.equal(rep.ways, 1, label=f"16x16 column {c} bank ways")

    check.raises(ValueError, ctx.solution.shared_tile_word_index, -1, 0, 16, label="row < 0")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 0, -1, 16, label="col < 0")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 16, 0, 16, label="row >= dim")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 0, 16, 16, label="col >= dim")
    check.raises(ValueError, ctx.solution.shared_tile_word_index, 0, 0, 0, label="tile_dim <= 0")


@case("worked example (WebGPU): 3x4 tiled WGSL transpose in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array(
        [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [9.0, 10.0, 11.0, 12.0]],
        dtype=np.float32,
    )
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"transpose_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.that(got.flags["C_CONTIGUOUS"], "transpose_wgsl: output must be C-contiguous")
        check.shape(got, expected.shape, label="transpose_wgsl")
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="worked example transpose")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        _check_transpose_gpu_work(gpu_ctx, x.nbytes, "worked example transpose")


@case("non-multiple and rectangular shapes match exact transpose", requires="webgpu")
def gpu_non_multiple_shapes(ctx):
    # Catches swapped_output_tile_coords, missing_output_bounds, and non_uniform_barrier.
    shapes = [(1, 1), (1, 35), (35, 1), (16, 16), (17, 35), (32, 32), (129, 257), (512, 512)]
    with GuardedWGPU() as gpu_ctx:
        for shape in shapes:
            x = ctx.randn(*shape, scale=5.0)
            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            expected = np.ascontiguousarray(x.T, dtype=np.float32)
            check.shape(got, expected.shape, label=f"shape {shape}")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.that(got.flags["C_CONTIGUOUS"], f"transpose {shape}: output must be C-contiguous")
            check.allclose(got, expected, rtol=1e-6, atol=1e-6, label=f"transpose {shape}")
            _check_transpose_gpu_work(gpu_ctx, x.nbytes, f"transpose {shape}")


@case("single GPU dispatch and readback on rectangular matrix", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches cpu_numpy_cheat, dummy-dispatch, naive no-shared-memory, and multi-dispatch implementations.
    x = ctx.randn(129, 257, scale=2.0)
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.transpose_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(got.flags["C_CONTIGUOUS"], "transpose (129, 257): output must be C-contiguous")
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="transpose (129, 257)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_transpose_gpu_work(gpu_ctx, x.nbytes, "transpose (129, 257)")


@case("empty matrices and rank validation in transpose_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e1 = ctx.solution.transpose_wgsl(np.empty((0, 16), dtype=np.float32), ctx=gpu_ctx)
        e2 = ctx.solution.transpose_wgsl(np.empty((16, 0), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e1, (16, 0), label="empty rows")
        check.shape(e2, (0, 16), label="empty cols")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.transpose_wgsl,
        np.ones(16, dtype=np.float32),
        label="1-D input",
    )


@case("GPU tiled transpose runs within 3x of the reference on 1024x1024", requires="webgpu")
def gpu_transpose_speed(ctx):
    # Catches single_workgroup_slow (~10x slower) and CPU dummy-dispatch cheats on 1024x1024.
    x = ctx.randn(1024, 1024)
    expected = np.ascontiguousarray(x.T, dtype=np.float32)

    with GuardedWGPU() as guarded_ctx:
        guard(ctx)
        got = ctx.solution.transpose_wgsl(x.copy(), ctx=guarded_ctx)
        check_guard()
        check.that(got.flags["C_CONTIGUOUS"], "1024x1024 transpose: output must be C-contiguous")
        check.allclose(got, expected, rtol=1e-6, atol=1e-6, label="1024x1024 correctness")
        _check_transpose_gpu_work(guarded_ctx, x.nbytes, "1024x1024 speed check")

    with WGPUContext() as gpu_ctx:
        cand_ms, base_ms, ratio = compare_kernels(
            lambda: ctx.solution.transpose_wgsl(x, ctx=gpu_ctx),
            lambda: ctx.reference.transpose_wgsl(x, ctx=gpu_ctx),
            warmup=2,
            repeats=5,
            sync_fn=gpu_ctx.sync,
        )
        check.at_most("slowdown", ratio, 3.0, unit="x")
        ctx.metric("candidate_ms", cand_ms, "ms")
        ctx.metric("reference_ms", base_ms, "ms")
