"""Tests for gpu-prefix-scan."""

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


def _check_scan_gpu_work(gpu_ctx: GuardedWGPU, n: int, label: str) -> None:
    tensor_bytes = n * 4
    check.that(
        len(gpu_ctx.dispatches_log) >= 1,
        f"{label}: expected at least 1 GPU dispatch",
    )
    total_storage = sum(int(d["total_storage_bytes"]) for d in gpu_ctx.dispatches_log)
    check.that(
        total_storage >= 2 * tensor_bytes,
        f"{label}: bound {total_storage} storage bytes, expected at least {2 * tensor_bytes} "
        "bytes for input and output arrays",
    )
    check.that(
        gpu_ctx.readback_bytes >= tensor_bytes,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {tensor_bytes} bytes",
    )
    block_scan_wgs: list[tuple[int, int, int]] = []
    for rec in gpu_ctx.dispatches_log:
        code = _strip_wgsl_comments(str(rec["wgsl"]))
        threads = _wgsl_workgroup_threads(code)
        if (
            _WORKGROUP_VAR_RE.search(code)
            and _BARRIER_RE.search(code)
            and (threads is None or threads > 1)
        ):
            wg = rec["workgroups"]
            assert isinstance(wg, tuple)
            block_scan_wgs.append(wg)
    check.that(
        len(block_scan_wgs) >= 1,
        f"{label}: WGSL shader must run a parallel block scan using var<workgroup>, "
        "workgroupBarrier(), and workgroup size > 1",
    )
    if n > 512:
        min_blocks = (n + 511) // 512
        check.that(
            len(gpu_ctx.dispatches_log) >= 2,
            f"{label}: multi-block scan for n={n} must compose block sums across at least 2 GPU dispatches",
        )
        check.that(
            any(wg[0] >= min_blocks for wg in block_scan_wgs),
            f"{label}: block-scan dispatch for n={n} must launch at least {min_blocks} workgroups "
            f"along x, got {block_scan_wgs}",
        )


def _expected_exclusive(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.empty((0,), dtype=np.float32)
    inc = np.cumsum(x, dtype=np.float64)
    exc = np.empty_like(inc)
    exc[0] = 0.0
    exc[1:] = inc[:-1]
    return exc.astype(np.float32)


def _expected_inclusive(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return np.empty((0,), dtype=np.float32)
    return np.cumsum(x, dtype=np.float64).astype(np.float32)


@case("worked example (CPU): conflict-free index mapping and Blelloch bank check", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.conflict_free_index(0), 0, label="conflict_free_index(0)")
    check.equal(ctx.solution.conflict_free_index(31), 31, label="conflict_free_index(31)")
    check.equal(ctx.solution.conflict_free_index(32), 33, label="conflict_free_index(32)")
    check.equal(ctx.solution.conflict_free_index(63), 64, label="conflict_free_index(63)")
    check.equal(ctx.solution.conflict_free_index(64), 66, label="conflict_free_index(64)")
    check.equal(ctx.solution.conflict_free_index(511), 526, label="conflict_free_index(511)")

    # Verify all Blelloch strides on a 512-element block hit 1-way (zero) bank conflicts.
    # Catches no_padding_bank_conflict mutant (16-way conflict at offset=16).
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_ways = 0
    offset = 1
    d = 256
    while d >= 1:
        ai_words = [ctx.solution.conflict_free_index(offset * (2 * t + 1) - 1) for t in range(d)]
        bi_words = [ctx.solution.conflict_free_index(offset * (2 * t + 2) - 1) for t in range(d)]
        for start in range(0, d, 32):
            rep_a = analyzer.analyze_word_indices(ai_words[start : start + 32])
            rep_b = analyzer.analyze_word_indices(bi_words[start : start + 32])
            max_ways = max(max_ways, rep_a.ways, rep_b.ways)
        offset *= 2
        d //= 2

    check.at_most("max_bank_ways", max_ways, 1, unit="ways")


@case("worked example (WebGPU): single-block exclusive and inclusive scan", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([3.0, 1.0, 7.0, 0.0, 4.0, 1.0, 6.0, 3.0], dtype=np.float32)
    exp_exc = np.array([0.0, 3.0, 4.0, 11.0, 11.0, 15.0, 16.0, 22.0], dtype=np.float32)
    exp_inc = np.array([3.0, 4.0, 11.0, 11.0, 15.0, 16.0, 22.0, 25.0], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got_exc, np.ndarray),
            f"exclusive_scan_wgsl: expected np.ndarray, got {type(got_exc).__name__}",
        )
        check.shape(got_exc, exp_exc.shape, label="exclusive_scan_wgsl")
        check.allclose(got_exc, exp_exc, rtol=1e-5, atol=1e-5, label="worked exclusive scan")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_scan_gpu_work(gpu_ctx, x.size, "worked exclusive scan")

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
        check_guard()
        check.shape(got_inc, exp_inc.shape, label="inclusive_scan_wgsl")
        check.allclose(got_inc, exp_inc, rtol=1e-5, atol=1e-5, label="worked inclusive scan")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_scan_gpu_work(gpu_ctx, x.size, "worked inclusive scan")


@case("conflict_free_index injectivity, compactness, and negative validation")
def conflict_free_properties(ctx):
    mapped = [ctx.solution.conflict_free_index(i) for i in range(512)]
    check.equal(len(set(mapped)), 512, label="distinct padded indices for 0..511")
    check.that(
        max(mapped) <= 527,
        f"conflict_free_index(511)={max(mapped)} exceeds compact 528-word buffer",
    )
    check.raises(ValueError, ctx.solution.conflict_free_index, -1, label="idx=-1")


@case("single-block scans across non-power-of-two lengths up to 512", requires="webgpu")
def gpu_single_block_lengths(ctx):
    # Catches forgot_clear_root and off_by_one_inclusive mutants.
    with GuardedWGPU() as gpu_ctx:
        for n in (1, 2, 3, 7, 32, 63, 128, 255, 256, 257, 511, 512):
            x = ctx.randn(n, scale=1.5)
            exp_exc = _expected_exclusive(x)
            exp_inc = _expected_inclusive(x)

            gpu_ctx.reset_counters()
            guard(ctx)
            got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_exc, (n,), label=f"exclusive shape n={n}")
            check.that(got_exc.dtype == np.float32, f"expected float32, got {got_exc.dtype}")
            check.allclose(got_exc, exp_exc, rtol=1e-4, atol=1e-4, label=f"exclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            _check_scan_gpu_work(gpu_ctx, n, f"exclusive n={n}")

            gpu_ctx.reset_counters()
            guard(ctx)
            got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_inc, (n,), label=f"inclusive shape n={n}")
            check.that(got_inc.dtype == np.float32, f"expected float32, got {got_inc.dtype}")
            check.allclose(got_inc, exp_inc, rtol=1e-4, atol=1e-4, label=f"inclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            _check_scan_gpu_work(gpu_ctx, n, f"inclusive n={n}")


@case("multi-block scans up to 4096 compose block offsets on GPU with 1 readback", requires="webgpu")
def gpu_multi_block_scans(ctx):
    # Catches missing_block_offsets, cpu_block_sums_readback, serial-1-thread, and cpu_numpy_cheat.
    for n in (513, 1024, 1500, 4096):
        x = ctx.uniform(n, low=-1.0, high=1.0)
        exp_exc = _expected_exclusive(x)
        exp_inc = _expected_inclusive(x)

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got_exc = ctx.solution.exclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_exc, (n,), label=f"multi-block exclusive shape n={n}")
            check.allclose(got_exc, exp_exc, rtol=1e-3, atol=1e-3, label=f"exclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", at_least=2, at_most=3, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            _check_scan_gpu_work(gpu_ctx, n, f"multi-block exclusive n={n}")

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got_inc = ctx.solution.inclusive_scan_wgsl(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.shape(got_inc, (n,), label=f"multi-block inclusive shape n={n}")
            check.allclose(got_inc, exp_inc, rtol=1e-3, atol=1e-3, label=f"inclusive n={n}")
            check.cost(gpu_ctx.counters, "dispatches", at_least=2, at_most=3, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            _check_scan_gpu_work(gpu_ctx, n, f"multi-block inclusive n={n}")


@case("empty inputs and rank validation in scan functions", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e_exc = ctx.solution.exclusive_scan_wgsl(np.empty((0,), dtype=np.float32), ctx=gpu_ctx)
        e_inc = ctx.solution.inclusive_scan_wgsl(np.empty((0,), dtype=np.float32), ctx=gpu_ctx)
        check_guard()
        check.shape(e_exc, (0,), label="empty exclusive")
        check.shape(e_inc, (0,), label="empty inclusive")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.exclusive_scan_wgsl,
        np.ones((2, 4), dtype=np.float32),
        label="2-D exclusive input",
    )
    check.raises(
        ValueError,
        ctx.solution.inclusive_scan_wgsl,
        np.ones((2, 4), dtype=np.float32),
        label="2-D inclusive input",
    )
