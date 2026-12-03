"""Tests for gpu-hierarchical-reduction."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from learnai.judge import case, check
from learnai.kit import Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUBuffer, WGPUContext

_WORKGROUP_VAR_RE = re.compile(r"\bvar\s*<\s*workgroup\s*>")
_BARRIER_RE = re.compile(r"\bworkgroupBarrier\s*\(\s*\)")
_ATOMIC_ADD_RE = re.compile(r"\batomicAdd\s*\(")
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
        "max_readback_elems",
        "dispatches_log",
        "readback_bytes",
    }

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self.max_readback_elems = 0
        self.dispatches_log: list[dict[str, object]] = []
        self.readback_bytes: int = 0

    def reset_counters(self) -> None:
        super().reset_counters()
        self.max_readback_elems = 0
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
        self.max_readback_elems = max(self.max_readback_elems, int(buf.size))
        self.readback_bytes += int(buf.nbytes)
        return super().read(buf)


def _check_hierarchical_gpu_work(
    gpu_ctx: GuardedWGPU,
    in_bytes: int,
    label: str,
    *,
    require_atomic: bool = False,
) -> None:
    check.that(
        len(gpu_ctx.dispatches_log) >= 1,
        f"{label}: expected at least 1 GPU dispatch",
    )
    total_storage = sum(int(d["total_storage_bytes"]) for d in gpu_ctx.dispatches_log)
    check.that(
        total_storage >= in_bytes + 4,
        f"{label}: bound {total_storage} storage bytes, expected at least {in_bytes + 4} bytes "
        "for input and scalar output",
    )
    check.that(
        gpu_ctx.readback_bytes >= 4,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least 4 bytes for scalar output",
    )
    for idx, rec in enumerate(gpu_ctx.dispatches_log):
        code = _strip_wgsl_comments(str(rec["wgsl"]))
        threads = _wgsl_workgroup_threads(code)
        check.that(
            bool(_WORKGROUP_VAR_RE.search(code))
            and bool(_BARRIER_RE.search(code))
            and (threads is None or threads > 1),
            f"{label} (dispatch {idx + 1}): WGSL shader must perform parallel shared-memory "
            "reduction using var<workgroup>, workgroupBarrier(), and workgroup size > 1",
        )
        if require_atomic:
            check.that(
                bool(_ATOMIC_ADD_RE.search(code)),
                f"{label}: privatized atomic reduction shader must call atomicAdd",
            )


@case("worked example (CPU): two_pass_workgroups grid sizing", public=True)
def worked_example_cpu(ctx):
    check.equal(ctx.solution.two_pass_workgroups(0), (0, 0), label="n=0")
    check.equal(ctx.solution.two_pass_workgroups(1), (1, 0), label="n=1")
    check.equal(ctx.solution.two_pass_workgroups(512), (1, 0), label="n=512")
    check.equal(ctx.solution.two_pass_workgroups(513), (2, 1), label="n=513")
    check.equal(ctx.solution.two_pass_workgroups(65_536), (128, 1), label="n=65536")
    check.equal(ctx.solution.two_pass_workgroups(100_000), (196, 1), label="n=100000")


@case("worked example (WebGPU): two-pass float32 sum and privatized int32 atomic sum", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    xf = np.array([1.5, -0.5, 2.0, 4.0, 3.0], dtype=np.float32)
    xi = np.array([10, -3, 7, 6, -5], dtype=np.int32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got_f = ctx.solution.two_pass_reduce_sum(xf.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got_f, (float, np.floating)),
            f"two_pass_reduce_sum: expected float, got {type(got_f).__name__}",
        )
        check.allclose(np.float32(got_f), np.float32(10.0), rtol=1e-5, atol=1e-5, label="worked float sum")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_hierarchical_gpu_work(gpu_ctx, xf.nbytes, "worked float sum")

    with GuardedWGPU() as gpu_ctx:
        cnt = gpu_ctx.alloc((1,), dtype=np.uint32)
        guard(ctx)
        got_i = ctx.solution.privatized_atomic_sum_i32(xi.copy(), ctx=gpu_ctx, counter=cnt)
        check_guard()
        check.equal(int(got_i), 15, label="worked int32 atomic sum")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_hierarchical_gpu_work(
            gpu_ctx, xi.nbytes, "worked int32 atomic sum", require_atomic=True
        )
        atomics = int(cnt.read()[0])
        check.equal(atomics, 1, label="worked atomicAdd count")


@case("two_pass_workgroups custom block parameters and validation")
def workgroups_custom_and_validation(ctx):
    # Catches wrong_workgroup_count (floor division) mutant.
    check.equal(ctx.solution.two_pass_workgroups(100, block_size=64, elems_per_thread=1), (2, 1), label="custom (100, 64, 1)")
    check.equal(ctx.solution.two_pass_workgroups(128, block_size=64, elems_per_thread=2), (1, 0), label="custom exact")
    check.equal(ctx.solution.two_pass_workgroups(129, block_size=64, elems_per_thread=2), (2, 1), label="custom +1")
    check.equal(ctx.solution.two_pass_workgroups(1_000_000, block_size=256, elems_per_thread=4), (977, 1), label="1M span 1024")

    check.raises(ValueError, ctx.solution.two_pass_workgroups, -1, label="n < 0")
    check.raises(ValueError, ctx.solution.two_pass_workgroups, 10, 0, 2, label="block_size=0")
    check.raises(ValueError, ctx.solution.two_pass_workgroups, 10, 256, 0, label="elems_per_thread=0")


@case("two-pass GPU reduction for n > 512 uses exactly 2 dispatches and 1 scalar readback", requires="webgpu")
def gpu_two_pass_large(ctx):
    # Catches cpu_partials_readback, missing_pass2_reduction, forgot_second_element_load, serial-loop, and cpu_numpy_cheat.
    for n in (513, 65_536, 100_000):
        x = ctx.uniform(n, low=-1.0, high=1.0)
        expected = float(np.sum(x, dtype=np.float64))

        with GuardedWGPU() as gpu_ctx:
            guard(ctx)
            got = ctx.solution.two_pass_reduce_sum(x.copy(), ctx=gpu_ctx)
            check_guard()
            check.allclose(
                np.float32(got),
                np.float32(expected),
                rtol=1e-3,
                atol=1e-2,
                label=f"two_pass_reduce_sum n={n}",
            )
            check.cost(gpu_ctx.counters, "dispatches", exactly=2, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            check.at_most("readback_elements", gpu_ctx.max_readback_elems, 1, unit="elements")
            _check_hierarchical_gpu_work(gpu_ctx, x.nbytes, f"two_pass_reduce_sum n={n}")


@case("privatized int32 atomic sum executes exactly 1 atomicAdd per workgroup", requires="webgpu")
def gpu_privatized_atomics(ctx):
    # Catches per_thread_atomic_add, forgot_second_element_load, serial-loop, and cpu_numpy_cheat.
    for n in (257, 1024, 65_536, 100_000):
        x = ctx.rng.integers(-500, 501, size=n, dtype=np.int32)
        expected = int(np.sum(x, dtype=np.int64))
        expected_wg = (n + 511) // 512

        with GuardedWGPU() as gpu_ctx:
            cnt = gpu_ctx.alloc((1,), dtype=np.uint32)
            guard(ctx)
            got = ctx.solution.privatized_atomic_sum_i32(x.copy(), ctx=gpu_ctx, counter=cnt)
            check_guard()
            check.equal(int(got), expected, label=f"privatized_atomic_sum_i32 n={n}")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
            check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
            _check_hierarchical_gpu_work(
                gpu_ctx, x.nbytes, f"privatized_atomic_sum_i32 n={n}", require_atomic=True
            )
            atomics = int(cnt.read()[0])
            check.that(
                atomics >= 1,
                f"atomic_adds: expected {expected_wg} global atomicAdd calls, got 0",
            )
            check.at_most("atomic_adds", atomics, expected_wg, unit="atomics")
            check.equal(atomics, expected_wg, label=f"exact atomic_adds n={n}")


@case("empty arrays, default counter=None, and rank validation", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        zf = ctx.solution.two_pass_reduce_sum(np.empty((0,), dtype=np.float32), ctx=gpu_ctx)
        zi = ctx.solution.privatized_atomic_sum_i32(np.empty((0,), dtype=np.int32), ctx=gpu_ctx)
        check_guard()
        check.equal(float(zf), 0.0, label="empty float sum")
        check.equal(int(zi), 0, label="empty int32 sum")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    # Verify counter=None path allocates and frees its own internal counter cleanly.
    small = np.array([100, 200, -50], dtype=np.int32)
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.privatized_atomic_sum_i32(small, ctx=gpu_ctx)
        check_guard()
        check.equal(int(got), 250, label="counter=None sum")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")
        _check_hierarchical_gpu_work(gpu_ctx, small.nbytes, "counter=None sum", require_atomic=True)

    check.raises(
        ValueError,
        ctx.solution.two_pass_reduce_sum,
        np.ones((2, 4), dtype=np.float32),
        label="2-D float input",
    )
    check.raises(
        ValueError,
        ctx.solution.privatized_atomic_sum_i32,
        np.ones((2, 4), dtype=np.int32),
        label="2-D int32 input",
    )
