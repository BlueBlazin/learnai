"""Tests for gpu-tree-reduction."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from learnai.judge import case, check
from learnai.kit import BankConflictAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext

_WORKGROUP_VAR_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_WG_SIZE_RE = re.compile(
    r"@workgroup_size\s*\(\s*([^,)]+?)\s*(?:,\s*([^,)]+?)\s*)?(?:,\s*([^,)]+?)\s*)?,?\s*\)"
)
_CONST_INT_RE = re.compile(
    r"\b(?:const|override)\s+([A-Za-z_]\w*)\s*(?::\s*[ui]32\s*)?=\s*(\d+)[ui]?\s*;"
)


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


def _check_tree_reduction_gpu_work(
    gpu_ctx: GuardedWGPU, in_bytes: int, out_bytes: int, label: str
) -> None:
    check.that(
        len(gpu_ctx.dispatches_log) >= 1,
        f"{label}: expected at least 1 GPU dispatch",
    )
    total_storage = sum(int(d["total_storage_bytes"]) for d in gpu_ctx.dispatches_log)
    check.that(
        total_storage >= in_bytes + out_bytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {in_bytes + out_bytes} "
        "bytes for input and output",
    )
    check.that(
        gpu_ctx.readback_bytes >= out_bytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {out_bytes} bytes",
    )
    has_tree_shader = False
    for rec in gpu_ctx.dispatches_log:
        code = _strip_wgsl_comments(str(rec["wgsl"]))
        threads = _wgsl_workgroup_threads(code)
        if (
            _WORKGROUP_VAR_RE.search(code)
            and _BARRIER_RE.search(code)
            and (threads is None or threads > 1)
        ):
            has_tree_shader = True
            break
    check.that(
        has_tree_shader,
        f"{label}: WGSL shader must perform parallel tree reduction using var<workgroup>, "
        "workgroupBarrier(), and workgroup size > 1",
    )


@case("worked example (CPU): sequential reduction step for block_size=8 and 256", public=True)
def worked_example_cpu(ctx):
    left, right, active = ctx.solution.reduction_step_accesses(8, 4)
    check.equal(left, [0, 1, 2, 3, 0, 0, 0, 0], label="left_words(8, 4)")
    check.equal(right, [4, 5, 6, 7, 0, 0, 0, 0], label="right_words(8, 4)")
    check.equal(
        active,
        [True, True, True, True, False, False, False, False],
        label="active_mask(8, 4)",
    )

    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    l256, r256, m256 = ctx.solution.reduction_step_accesses(256, 128)
    for w in range(8):
        s = slice(w * 32, (w + 1) * 32)
        rep_l = analyzer.analyze_word_indices(l256[s], active_mask=m256[s])
        rep_r = analyzer.analyze_word_indices(r256[s], active_mask=m256[s])
        check.that(rep_l.conflict_free, f"warp {w} left read had {rep_l.ways}-way conflict")
        check.that(rep_r.conflict_free, f"warp {w} right read had {rep_r.ways}-way conflict")


@case("all 256-thread reduction steps have 1-way bank access and 0 divergence for stride >= 32", public=True)
def all_strides_hardware_checks(ctx):
    # Catches interleaved_divergent and interleaved_strided_bank_conflict mutants with hardware diagnostics first.
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_ways = 0
    divergent_warps_ge32 = 0
    step_sets: list[tuple[int, set[int], set[int]]] = []

    stride = 128
    while stride >= 1:
        left, right, mask = ctx.solution.reduction_step_accesses(256, stride)
        check.equal(len(left), 256, label=f"len(left) stride={stride}")
        check.equal(len(right), 256, label=f"len(right) stride={stride}")
        check.equal(len(mask), 256, label=f"len(mask) stride={stride}")

        active_pairs = [(l_i, r_i) for l_i, r_i, m_i in zip(left, right, mask, strict=True) if m_i]
        check.equal(len(active_pairs), stride, label=f"active count stride={stride}")
        step_sets.append(
            (
                stride,
                {l_i for l_i, _ in active_pairs},
                {r_i for _, r_i in active_pairs},
            )
        )

        for w in range(8):
            sl = slice(w * 32, (w + 1) * 32)
            w_mask = mask[sl]
            active_in_warp = sum(bool(v) for v in w_mask)
            if stride >= 32 and 0 < active_in_warp < 32:
                divergent_warps_ge32 += 1
            rep_l = analyzer.analyze_word_indices(left[sl], active_mask=w_mask)
            rep_r = analyzer.analyze_word_indices(right[sl], active_mask=w_mask)
            max_ways = max(max_ways, rep_l.ways, rep_r.ways)

        stride //= 2

    check.at_most("max_bank_ways", max_ways, 1, unit="ways")
    check.at_most("divergent_warps_ge32", divergent_warps_ge32, 0, unit="warps")

    for stride_val, left_set, right_set in step_sets:
        check.equal(left_set, set(range(stride_val)), label=f"left targets stride={stride_val}")
        check.equal(
            right_set,
            set(range(stride_val, 2 * stride_val)),
            label=f"right sources stride={stride_val}",
        )


@case("worked example (WebGPU): row tree reduction in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([[1.0, 2.0, 3.0, 4.0], [-2.5, 5.0, 0.5, 1.0]], dtype=np.float32)
    expected = np.array([10.0, 4.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"block_reduce_sum: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="block_reduce_sum")
        check.allclose(got, expected, rtol=1e-5, atol=1e-5, label="worked example sums")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        _check_tree_reduction_gpu_work(gpu_ctx, x.nbytes, expected.nbytes, "worked example reduce")


@case("reduction_step_accesses validation and smaller power-of-two blocks")
def reduction_step_validation(ctx):
    # Full sweep for block_size=64.
    for stride in (32, 16, 8, 4, 2, 1):
        left, right, mask = ctx.solution.reduction_step_accesses(64, stride)
        check.equal(left[:stride], list(range(stride)), label=f"left(64, {stride})")
        check.equal(right[:stride], list(range(stride, 2 * stride)), label=f"right(64, {stride})")
        check.equal(left[stride:], [0] * (64 - stride), label=f"inactive left(64, {stride})")
        check.equal(right[stride:], [0] * (64 - stride), label=f"inactive right(64, {stride})")
        check.equal(mask, [i < stride for i in range(64)], label=f"mask(64, {stride})")

    check.raises(ValueError, ctx.solution.reduction_step_accesses, 1, 1, label="block_size=1")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 6, 2, label="non-pow2 block")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 0, label="stride=0")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 3, label="non-pow2 stride")
    check.raises(ValueError, ctx.solution.reduction_step_accesses, 16, 16, label="stride=block")


@case("WGSL tree reduction handles lengths across 1, 256, 512, and 768", requires="webgpu")
def gpu_varied_lengths(ctx):
    # Catches missing_second_half_load (N > 256) and missing_last_reduction_step (N >= 2).
    with GuardedWGPU() as gpu_ctx:
        for n_rows, n_cols in [
            (3, 1),
            (4, 2),
            (5, 7),
            (4, 32),
            (6, 127),
            (4, 255),
            (4, 256),
            (5, 257),
            (8, 384),
            (8, 512),
            (6, 768),
        ]:
            x = ctx.randn(n_rows, n_cols, scale=2.0)
            gpu_ctx.reset_counters()
            guard(ctx)
            got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
            check_guard()
            expected = x.sum(axis=1, dtype=np.float32)
            check.shape(got, (n_rows,), label=f"shape ({n_rows}, {n_cols})")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-4, atol=1e-4, label=f"reduce ({n_rows}, {n_cols})")
            _check_tree_reduction_gpu_work(
                gpu_ctx, x.nbytes, expected.nbytes, f"reduce ({n_rows}, {n_cols})"
            )


@case("batched 64x512 reduction uses exactly 1 GPU dispatch and 1 readback", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches per_row_dispatches, cpu_numpy_cheat, dummy-dispatch, and serial-loop cheats.
    x = ctx.randn(64, 512, scale=1.5)
    expected = x.sum(axis=1, dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.block_reduce_sum(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="reduce (64, 512)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_tree_reduction_gpu_work(gpu_ctx, x.nbytes, expected.nbytes, "reduce (64, 512)")


@case("empty inputs and rank validation in block_reduce_sum", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_rows = ctx.solution.block_reduce_sum(np.empty((0, 16), dtype=np.float32), ctx=gpu_ctx)
        e_cols = ctx.solution.block_reduce_sum(np.empty((5, 0), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e_rows, (0,), label="empty rows")
        check.allclose(e_cols, np.zeros(5, dtype=np.float32), label="zero cols")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.block_reduce_sum,
        np.ones(16, dtype=np.float32),
        label="1-D input",
    )
