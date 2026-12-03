"""Tests for kernel-fused-rmsnorm-residual."""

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


def _torch_fwd_bwd(
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    dy: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tx = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    tr = torch.tensor(residual, dtype=torch.float32, requires_grad=True)
    tw = torch.tensor(weight, dtype=torch.float32, requires_grad=True)
    th = tx + tr
    rstd = torch.rsqrt(th.pow(2).mean(dim=-1, keepdim=True) + eps)
    ty = th * rstd * tw
    ty.backward(torch.tensor(dy, dtype=torch.float32))
    assert tx.grad is not None and tw.grad is not None
    return (
        ty.detach().numpy(),
        th.detach().numpy(),
        tx.grad.detach().numpy(),
        tw.grad.detach().numpy(),
    )


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {
        "reset_counters",
        "fresh_counters",
        "dispatches_log",
        "readback_bytes",
        "readbacks_log",
        "uploaded_digests",
    }

    def __init__(self, device=None) -> None:
        super().__init__(device=device)
        self.dispatches_log: list[dict[str, object]] = []
        self.readback_bytes: int = 0
        self.readbacks_log: list[np.ndarray] = []
        self.uploaded_digests: list[str] = []

    def reset_counters(self) -> None:
        super().reset_counters()
        self.dispatches_log.clear()
        self.readback_bytes = 0
        self.readbacks_log.clear()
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
        self.readbacks_log.append(arr)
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


def _has_parallel_reduction_shader(dispatches_log: list[dict[str, object]]) -> bool:
    for rec in dispatches_log:
        code = _strip_wgsl_comments(str(rec["wgsl"]))
        threads = _wgsl_workgroup_threads(code)
        if (
            _WORKGROUP_ARRAY_RE.search(code)
            and _BARRIER_RE.search(code)
            and (threads is None or threads > 1)
        ):
            return True
    return False


def _readback_matches(
    readbacks: list[np.ndarray],
    expected: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> bool:
    for rb in readbacks:
        if rb.size == expected.size and np.allclose(
            rb.reshape(expected.shape), expected, rtol=rtol, atol=atol
        ):
            return True
    return False


def _readback_matches_dweight(
    readbacks: list[np.ndarray],
    expected_dw: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> bool:
    cols = expected_dw.shape[0]
    for rb in readbacks:
        if rb.size == cols and np.allclose(rb.reshape(cols), expected_dw, rtol=rtol, atol=atol):
            return True
        if rb.ndim >= 2 and rb.shape[-1] == cols:
            reduced = rb.reshape(-1, cols).sum(axis=0)
            if np.allclose(reduced, expected_dw, rtol=rtol, atol=atol):
                return True
    return False


def _check_fwd_gpu_work(
    gpu_ctx: GuardedWGPU,
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    expected_y: np.ndarray,
    expected_h: np.ndarray,
    label: str,
) -> None:
    rows, cols = x.shape
    _check_uploaded_inputs(gpu_ctx, [x, residual, weight], label)
    expected_storage = (4 * rows * cols + cols) * 4
    check.that(
        len(gpu_ctx.dispatches_log) == 1,
        f"{label}: expected exactly 1 forward GPU dispatch, got {len(gpu_ctx.dispatches_log)}",
    )
    rec = gpu_ctx.dispatches_log[0]
    total_storage = int(rec["total_storage_bytes"])
    check.that(
        total_storage >= expected_storage,
        f"{label}: bound {total_storage} storage bytes, expected at least {expected_storage} bytes",
    )
    check.that(
        gpu_ctx.readback_bytes >= 2 * rows * cols * 4,
        f"{label}: read back {gpu_ctx.readback_bytes} bytes, expected at least {2 * rows * cols * 4}",
    )
    check.that(
        _has_parallel_reduction_shader(gpu_ctx.dispatches_log),
        f"{label}: forward WGSL shader must use var<workgroup> arrays, workgroupBarrier(), and workgroup size > 1",
    )
    check.that(
        _readback_matches(gpu_ctx.readbacks_log, expected_y, rtol=1e-4, atol=1e-4),
        f"{label}: y output was not produced by a matching GPU readback",
    )
    check.that(
        _readback_matches(gpu_ctx.readbacks_log, expected_h, rtol=1e-5, atol=1e-5),
        f"{label}: h output was not produced by a matching GPU readback",
    )


def _check_bwd_gpu_work(
    gpu_ctx: GuardedWGPU,
    dy: np.ndarray,
    h: np.ndarray,
    weight: np.ndarray,
    expected_dx: np.ndarray,
    expected_dw: np.ndarray,
    label: str,
) -> None:
    _check_uploaded_inputs(gpu_ctx, [dy, h, weight], label)
    n_disp = len(gpu_ctx.dispatches_log)
    check.that(
        1 <= n_disp <= 2,
        f"{label}: expected 1 or 2 backward GPU dispatches, got {n_disp}",
    )
    check.that(
        _has_parallel_reduction_shader(gpu_ctx.dispatches_log),
        f"{label}: backward WGSL shader must use var<workgroup> arrays, workgroupBarrier(), and workgroup size > 1",
    )
    check.that(
        _readback_matches(gpu_ctx.readbacks_log, expected_dx, rtol=1e-4, atol=1e-4),
        f"{label}: dx output was not produced by a matching GPU readback",
    )
    check.that(
        _readback_matches_dweight(gpu_ctx.readbacks_log, expected_dw, rtol=1e-4, atol=1e-4),
        f"{label}: dweight output (or its row partials) was not produced by a matching GPU readback",
    )


@case("worked example (CPU): global memory traffic reduction of fusion", public=True)
def worked_example_cpu(ctx):
    # Catches wrong_bytes_accounting on CPU-only CI runners.
    check.equal(
        ctx.solution.rmsnorm_residual_bytes(4, 16),
        (1344, 1088),
        label="rmsnorm_residual_bytes(4, 16)",
    )
    check.equal(
        ctx.solution.rmsnorm_residual_bytes(128, 1024),
        (2625536, 2101248),
        label="rmsnorm_residual_bytes(128, 1024)",
    )


@case("rmsnorm_residual_bytes edge cases and validation", public=True)
def bytes_edge_cases_cpu(ctx):
    check.equal(ctx.solution.rmsnorm_residual_bytes(0, 64), (0, 0), label="zero rows")
    check.equal(ctx.solution.rmsnorm_residual_bytes(8, 0), (0, 0), label="zero cols")
    check.equal(ctx.solution.rmsnorm_residual_bytes(1, 1), (24, 20), label="1x1")
    unfused, fused = ctx.solution.rmsnorm_residual_bytes(256, 4096)
    check.equal(unfused - fused, 256 * 4096 * 4, label="saved bytes equals h matrix")
    check.raises(ValueError, ctx.solution.rmsnorm_residual_bytes, -1, 16, label="negative rows")
    check.raises(ValueError, ctx.solution.rmsnorm_residual_bytes, 4, -8, label="negative cols")


@case("worked example (WebGPU): 2x4 fused forward and backward", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x = np.array([[1.0, -1.0, 2.0, 0.0], [0.5, 1.5, -0.5, 0.5]], dtype=np.float32)
    r = np.array([[0.0, 2.0, -1.0, 1.0], [0.5, -0.5, 1.5, -0.5]], dtype=np.float32)
    w = np.array([1.0, 0.5, 2.0, 1.5], dtype=np.float32)
    dy = np.array([[1.0, 0.0, -1.0, 2.0], [0.5, -1.0, 0.5, 1.0]], dtype=np.float32)
    exp_y, exp_h, exp_dx, exp_dw = _torch_fwd_bwd(x, r, w, dy, eps=1e-5)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        y, h = ctx.solution.fused_rmsnorm_residual_fwd(x.copy(), r.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
        check_guard()
        check.that(isinstance(y, np.ndarray) and isinstance(h, np.ndarray), "fwd must return two np.ndarrays")
        check.that(y.flags["C_CONTIGUOUS"] and h.flags["C_CONTIGUOUS"], "fwd outputs must be C-contiguous")
        check.allclose(y, exp_y, rtol=1e-4, atol=1e-4, label="worked example y")
        check.allclose(h, exp_h, rtol=1e-5, atol=1e-5, label="worked example h")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches", metric="fwd_dispatches")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=5, unit="buffers", metric="fwd_buffers")
        _check_fwd_gpu_work(gpu_ctx, x, r, w, exp_y, exp_h, "worked example fwd")

        gpu_ctx.reset_counters()
        guard(ctx)
        dx, dw = ctx.solution.fused_rmsnorm_residual_bwd(dy.copy(), h.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
        check_guard()
        check.that(isinstance(dx, np.ndarray) and isinstance(dw, np.ndarray), "bwd must return two np.ndarrays")
        check.that(dx.flags["C_CONTIGUOUS"] and dw.flags["C_CONTIGUOUS"], "bwd outputs must be C-contiguous")
        check.allclose(dx, exp_dx, rtol=1e-4, atol=1e-4, label="worked example dx")
        check.allclose(dw, exp_dw, rtol=1e-4, atol=1e-4, label="worked example dweight")
        check.cost(gpu_ctx.counters, "dispatches", at_most=2, unit="dispatches", metric="bwd_dispatches")
        _check_bwd_gpu_work(gpu_ctx, dy, h, w, exp_dx, exp_dw, "worked example bwd")


@case("varied hidden widths from D=1 to D=1024 match PyTorch autograd", requires="webgpu")
def gpu_varied_widths(ctx):
    # Catches truncates_long_rows (D > 256), missing_bwd_coupling_term, missing_dweight_row_sum.
    shapes = [
        (3, 1),
        (5, 17),
        (4, 255),
        (4, 256),
        (5, 257),
        (6, 513),
        (8, 1024),
    ]
    with GuardedWGPU() as gpu_ctx:
        for rows, cols in shapes:
            x = ctx.randn(rows, cols, scale=1.5)
            r = ctx.randn(rows, cols, scale=1.5)
            w = ctx.uniform(cols, low=0.5, high=2.0)
            dy = ctx.randn(rows, cols, scale=1.0)
            exp_y, exp_h, exp_dx, exp_dw = _torch_fwd_bwd(x, r, w, dy, eps=1e-5)

            gpu_ctx.reset_counters()
            guard(ctx)
            y, h = ctx.solution.fused_rmsnorm_residual_fwd(x.copy(), r.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
            check_guard()
            check.shape(y, (rows, cols), label=f"y ({rows}, {cols})")
            check.shape(h, (rows, cols), label=f"h ({rows}, {cols})")
            check.allclose(y, exp_y, rtol=1e-4, atol=1e-4, label=f"fwd y ({rows}, {cols})")
            check.allclose(h, exp_h, rtol=1e-5, atol=1e-5, label=f"fwd h ({rows}, {cols})")
            check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches", metric="fwd_dispatches")
            _check_fwd_gpu_work(gpu_ctx, x, r, w, exp_y, exp_h, f"fwd ({rows}, {cols})")

            gpu_ctx.reset_counters()
            guard(ctx)
            dx, dw = ctx.solution.fused_rmsnorm_residual_bwd(dy.copy(), h.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
            check_guard()
            check.shape(dx, (rows, cols), label=f"dx ({rows}, {cols})")
            check.shape(dw, (cols,), label=f"dw ({rows}, {cols})")
            check.allclose(dx, exp_dx, rtol=1e-4, atol=1e-4, label=f"bwd dx ({rows}, {cols})")
            check.allclose(dw, exp_dw, rtol=1e-4, atol=1e-4, label=f"bwd dw ({rows}, {cols})")
            check.cost(gpu_ctx.counters, "dispatches", at_most=2, unit="dispatches", metric="bwd_dispatches")
            _check_bwd_gpu_work(gpu_ctx, dy, h, w, exp_dx, exp_dw, f"bwd ({rows}, {cols})")


@case("custom eps and near-zero residual rows stay finite and accurate", requires="webgpu")
def gpu_custom_eps_and_zeros(ctx):
    x = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1e-3, -1e-3, 2e-3, -2e-3, 0.0, 1e-3],
            [3.0, -2.0, 1.0, 4.0, -5.0, 2.0],
        ],
        dtype=np.float32,
    )
    r = np.zeros_like(x)
    w = np.array([1.2, 0.8, 1.5, 0.6, 2.0, 0.9], dtype=np.float32)
    dy = ctx.randn(3, 6, scale=1.0)
    eps = 1e-3
    exp_y, exp_h, exp_dx, exp_dw = _torch_fwd_bwd(x, r, w, dy, eps=eps)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        y, h = ctx.solution.fused_rmsnorm_residual_fwd(x.copy(), r.copy(), w.copy(), eps=eps, ctx=gpu_ctx)
        check_guard()
        check.finite(y, label="custom eps y")
        check.allclose(y, exp_y, rtol=1e-4, atol=1e-4, label="custom eps y")
        check.allclose(h, exp_h, rtol=1e-5, atol=1e-5, label="custom eps h")
        _check_fwd_gpu_work(gpu_ctx, x, r, w, exp_y, exp_h, "custom eps fwd")

        gpu_ctx.reset_counters()
        guard(ctx)
        dx, dw = ctx.solution.fused_rmsnorm_residual_bwd(dy.copy(), h.copy(), w.copy(), eps=eps, ctx=gpu_ctx)
        check_guard()
        check.finite(dx, label="custom eps dx")
        check.finite(dw, label="custom eps dw")
        check.allclose(dx, exp_dx, rtol=1e-4, atol=1e-4, label="custom eps dx")
        check.allclose(dw, exp_dw, rtol=1e-4, atol=1e-4, label="custom eps dw")
        _check_bwd_gpu_work(gpu_ctx, dy, h, w, exp_dx, exp_dw, "custom eps bwd")


@case("single forward dispatch, zero scratch buffers, and bounded backward dispatches on 32x512", requires="webgpu")
def gpu_fusion_cost(ctx):
    # Catches two_dispatch_unfused_fwd and cpu_numpy_cheat.
    rows, cols = 32, 512
    x = ctx.randn(rows, cols, scale=1.5)
    r = ctx.randn(rows, cols, scale=1.5)
    w = ctx.uniform(cols, low=0.5, high=1.5)
    dy = ctx.randn(rows, cols, scale=1.0)
    exp_y, exp_h, exp_dx, exp_dw = _torch_fwd_bwd(x, r, w, dy, eps=1e-5)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        y, h = ctx.solution.fused_rmsnorm_residual_fwd(x.copy(), r.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
        check_guard()
        check.allclose(y, exp_y, rtol=1e-4, atol=1e-4, label="cost fwd y")
        check.allclose(h, exp_h, rtol=1e-5, atol=1e-5, label="cost fwd h")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches", metric="fwd_dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=2, unit="readbacks", metric="fwd_readbacks")
        check.cost(gpu_ctx.counters, "buffers_allocated", at_most=5, unit="buffers", metric="fwd_buffers")
        check.cost(
            gpu_ctx.counters,
            "bytes_allocated",
            at_most=(4 * rows * cols + cols) * 4,
            unit="bytes",
            metric="fwd_bytes",
        )
        _check_fwd_gpu_work(gpu_ctx, x, r, w, exp_y, exp_h, "cost fwd")

        gpu_ctx.reset_counters()
        guard(ctx)
        dx, dw = ctx.solution.fused_rmsnorm_residual_bwd(dy.copy(), h.copy(), w.copy(), eps=1e-5, ctx=gpu_ctx)
        check_guard()
        check.allclose(dx, exp_dx, rtol=1e-4, atol=1e-4, label="cost bwd dx")
        check.allclose(dw, exp_dw, rtol=1e-4, atol=1e-4, label="cost bwd dw")
        check.cost(gpu_ctx.counters, "dispatches", at_most=2, unit="dispatches", metric="bwd_dispatches")
        _check_bwd_gpu_work(gpu_ctx, dy, h, w, exp_dx, exp_dw, "cost bwd")


@case("empty inputs and shape validation", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        y0, h0 = ctx.solution.fused_rmsnorm_residual_fwd(
            np.empty((0, 8), dtype=np.float32),
            np.empty((0, 8), dtype=np.float32),
            np.ones(8, dtype=np.float32),
            ctx=gpu_ctx,
        )
        dx0, dw0 = ctx.solution.fused_rmsnorm_residual_bwd(
            np.empty((0, 8), dtype=np.float32),
            np.empty((0, 8), dtype=np.float32),
            np.ones(8, dtype=np.float32),
            ctx=gpu_ctx,
        )
        yd0, hd0 = ctx.solution.fused_rmsnorm_residual_fwd(
            np.empty((4, 0), dtype=np.float32),
            np.empty((4, 0), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            ctx=gpu_ctx,
        )
        dxd0, dwd0 = ctx.solution.fused_rmsnorm_residual_bwd(
            np.empty((4, 0), dtype=np.float32),
            np.empty((4, 0), dtype=np.float32),
            np.empty(0, dtype=np.float32),
            ctx=gpu_ctx,
        )
        check_guard()
        check.shape(y0, (0, 8), label="empty fwd y")
        check.shape(h0, (0, 8), label="empty fwd h")
        check.shape(dx0, (0, 8), label="empty bwd dx")
        check.equal(dw0, np.zeros(8, dtype=np.float32), label="empty bwd dweight")
        check.shape(yd0, (4, 0), label="D=0 fwd y")
        check.shape(hd0, (4, 0), label="D=0 fwd h")
        check.shape(dxd0, (4, 0), label="D=0 bwd dx")
        check.shape(dwd0, (0,), label="D=0 bwd dweight")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_fwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 5), dtype=np.float32),
        np.ones(4, dtype=np.float32),
        label="mismatched residual shape",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_bwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 4), dtype=np.float32),
        np.ones(3, dtype=np.float32),
        label="mismatched weight shape",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_fwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 4), dtype=np.float32),
        np.ones(4, dtype=np.float32),
        0.0,
        label="fwd eps <= 0",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_bwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 4), dtype=np.float32),
        np.ones(4, dtype=np.float32),
        -1e-5,
        label="bwd eps <= 0",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_fwd,
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        label="fwd non-2D input",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_bwd,
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        label="bwd non-2D input",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_fwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 4), dtype=np.float32),
        np.ones((1, 4), dtype=np.float32),
        label="fwd non-1D weight",
    )
    check.raises(
        ValueError,
        ctx.solution.fused_rmsnorm_residual_bwd,
        np.ones((2, 4), dtype=np.float32),
        np.ones((2, 4), dtype=np.float32),
        np.ones((1, 4), dtype=np.float32),
        label="bwd non-1D weight",
    )
