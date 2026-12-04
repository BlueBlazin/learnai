"""Tests for forge-wgsl-reduction, a lesson of the chain `forge`."""

import re
import struct
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


@contextmanager
def _count_gpu_dispatches(fg):
    """Wrap the shared wgpu device to count dispatch_workgroups calls."""
    dev = fg.get_wgpu_device()
    dispatches: list[tuple[int, ...]] = []
    orig_cce = dev.create_command_encoder

    def wrapped_cce(*args, **kwargs):
        enc = orig_cce(*args, **kwargs)
        orig_bcp = enc.begin_compute_pass

        def wrapped_bcp(*bargs, **bkwargs):
            cp = orig_bcp(*bargs, **bkwargs)
            orig_dw = cp.dispatch_workgroups

            def wrapped_dw(*dargs, **dkwargs):
                dispatches.append(tuple(int(v) for v in dargs))
                return orig_dw(*dargs, **dkwargs)

            cp.dispatch_workgroups = wrapped_dw
            return cp

        enc.begin_compute_pass = wrapped_bcp
        return enc

    dev.create_command_encoder = wrapped_cce
    try:
        yield dispatches
    finally:
        dev.create_command_encoder = orig_cce


class _RMSNorm(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.linspace(0.5, 1.5, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight


class _Softmax(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.softmax(z, dim=-1)


@case("CPU: partition, WGSL tree-reduction structure, amax init, and uniform packing", public=True)
def cpu_partition_wgsl_and_pack(ctx):
    # Catches scalar_and_full_epi_mixed, amax_init_zero, no_strided_loop,
    # missing_workgroup_barrier, wrong_workgroup_grid, missing_full_epi_recompute
    fg = ctx.solution

    # 1. RMSNorm partition + WGSL structure + params packing
    torch.manual_seed(0)
    x = torch.randn(2, 3, 128)
    g_rms, weights = fg.from_fx(_RMSNorm(128), x)
    plan_rms = fg.fuse_reductions(g_rms)
    check.equal(len(plan_rms.kernels), 1, label="RMSNorm fuses into 1 reduction kernel")
    k_rms = plan_rms.kernels[0]

    pro, red, sepi, fepi = fg._partition_reduction_kernel(k_rms)
    check.equal(pro, ["pow_1"], label="RMSNorm prologue")
    check.equal(red, "mean_sum", label="RMSNorm reduce node")
    check.equal(sepi, ["mean", "add", "rsqrt"], label="RMSNorm scalar epilogue")
    check.equal(fepi, ["mul", "mul_1"], label="RMSNorm full-row epilogue")

    # Reject non-reduction kernel in _partition_reduction_kernel
    g_ew = fg.Graph()
    g_ew.add_input("a", (4,))
    g_ew.add_node("b", "relu", ("a",))
    g_ew.set_outputs(["b"])
    k_ew = fg.fuse_elementwise(g_ew).kernels[0]
    check.raises(
        fg.GraphError,
        fg._partition_reduction_kernel,
        k_ew,
        label="_partition_reduction_kernel on non-reduction kernel",
    )

    wgsl_rms = fg.emit_reduction_wgsl(k_rms)
    check.that(
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;" in wgsl_rms
        and "@group(0) @binding(1) var<storage, read> weights: array<f32>;" in wgsl_rms
        and "@group(0) @binding(2) var<uniform> params: Params;" in wgsl_rms,
        "reduction WGSL must use the 3-binding single-arena contract",
    )
    check.that("var<workgroup>" in wgsl_rms, "reduction WGSL must allocate var<workgroup> shared memory")
    check.that(
        wgsl_rms.count("workgroupBarrier()") >= 2,
        f"reduction WGSL must call workgroupBarrier() after load and inside tree loop, found {wgsl_rms.count('workgroupBarrier()')}",
    )
    check.that(
        bool(
            re.search(
                r"(?:for\s*\([^;]*;\s*[^;]*<\s*params\.reduce_size"
                r"|while\s*\([^)]*<\s*params\.reduce_size"
                r"|loop\s*\{(?:(?!workgroupBarrier)[\s\S])*?params\.reduce_size)",
                wgsl_rms,
            )
        ),
        "reduction WGSL must loop over params.reduce_size (for, while, or loop)",
    )
    check.raises(
        fg.GraphError,
        fg.emit_reduction_wgsl,
        k_rms,
        {},
        label="emit_reduction_wgsl with missing output offset",
    )

    liv = fg.compute_liveness(plan_rms)
    ap = fg.plan_arena(liv, align=256)
    w_name = next(iter(weights))
    p_rms, wg_rms = fg.pack_reduction_params(k_rms, ap.offsets, {w_name: 0})
    check.equal(len(p_rms) % 16, 0, label="RMSNorm params 16-byte aligned")
    words_rms = struct.unpack(f"<{len(p_rms) // 4}I", p_rms)
    check.equal(words_rms[:3], (6, 128, 1), label="RMSNorm (outer_size, reduce_size, inner_size)")
    check.equal(wg_rms, (6, 1, 1), label="RMSNorm workgroup grid")

    # 2. Softmax: kernel 0 checks amax negative identity; kernel 1 checks full_epi recomputes prologue exp
    g_sm, _ = fg.from_fx(_Softmax(), torch.randn(2, 3, 96))
    plan_sm = fg.fuse_reductions(g_sm)
    check.equal(len(plan_sm.kernels), 2, label="Softmax fuses into 2 reduction kernels")

    wgsl_max = fg.emit_reduction_wgsl(plan_sm.kernels[0])
    max_main = wgsl_max.split("fn main")[1]
    pre_loop = re.split(r"\b(?:for|while|loop)\b", max_main, maxsplit=1)[0]
    check.that(
        not re.search(r"var\s+\w+\s*(?::\s*f32\s*)?=\s*(?:0(?:\.0*)?f?|f32\(\s*0(?:\.0*)?f?\s*\))\s*;", pre_loop),
        "amax shader must initialize its accumulator to a large negative float or -inf, not 0.0",
    )
    check.that(
        bool(
            re.search(
                r"var\s+\w+\s*(?::\s*f32\s*)?=\s*(?:-\d|-\.\d|f32\(\s*-|bitcast<f32>\(\s*(?:0x[fF]{2}800000u?|4286578688u?)\s*\))",
                pre_loop,
            )
        ),
        "amax shader accumulator must start with a negative float literal or -inf bitcast (e.g. -3.4028234e38 or bitcast<f32>(0xff800000u))",
    )

    wgsl_sum = fg.emit_reduction_wgsl(plan_sm.kernels[1])
    sum_main = wgsl_sum.split("fn main")[1]
    check.that(
        sum_main.count("exp(") >= 2,
        f"Softmax sum+div kernel main must recompute prologue exp() in full_epi loop, found {sum_main.count('exp(')} exp() calls",
    )

    # 3. Non-last-axis reduction (2, 9, 5) dim=1 -> outer=2, reduce=9, inner=5 -> gx=10
    g_mid = fg.Graph()
    g_mid.add_input("x", (2, 9, 5))
    g_mid.add_node("s", "sum", ("x",), {"dim": 1, "keepdim": False})
    g_mid.set_outputs(["s"])
    plan_mid = fg.fuse_reductions(g_mid)
    k_mid = plan_mid.kernels[0]
    p_mid, wg_mid = fg.pack_reduction_params(k_mid, {"x": 0, "s": 512})
    check.equal(len(p_mid) % 16, 0, label="non-last-axis params 16-byte aligned")
    w_mid = struct.unpack(f"<{len(p_mid) // 4}I", p_mid)
    check.equal(w_mid[:3], (2, 9, 5), label="non-last-axis (outer, reduce, inner)")
    check.equal(wg_mid, (10, 1, 1), label="non-last-axis workgroups == outer * inner == 10")
    check.at_most("workgroups_x", wg_mid[0], 10, unit="workgroups")

    # 4. Multi-axis reduction raises GraphError in pack_reduction_params
    g_multi = fg.Graph()
    g_multi.add_input("x", (2, 3, 4))
    g_multi.add_node("s", "sum", ("x",), {"dim": (0, 1), "keepdim": False})
    g_multi.set_outputs(["s"])
    k_multi = fg.fuse_reductions(g_multi).kernels[0]
    check.raises(
        fg.GraphError,
        fg.pack_reduction_params,
        k_multi,
        {"x": 0, "s": 256},
        label="pack_reduction_params rejects multi-axis reduction",
    )

    # 5. Scalar epilogue external operand and prologue node listed in kernel.outputs
    g_sc = fg.Graph()
    g_sc.add_input("x", (4, 32))
    g_sc.add_input("bias", (4,))
    g_sc.add_node("s", "sum", ("x",), {"dim": -1, "keepdim": False})
    g_sc.add_node("out", "add", ("s", "bias"))
    g_sc.set_outputs(["out"])
    k_sc = fg.fuse_reductions(g_sc).kernels[0]
    wgsl_sc = fg.emit_reduction_wgsl(k_sc)
    p_sc, wg_sc = fg.pack_reduction_params(k_sc, {"x": 0, "bias": 512, "out": 768})
    check.equal(wg_sc, (4, 1, 1), label="scalar_epi external operand grid")
    check.equal(len(p_sc) % 16, 0, label="scalar_epi external operand params aligned")
    check.that("s_in_" in wgsl_sc or "sin" in wgsl_sc or "row" in wgsl_sc, "scalar_epi must read external scalar operand")

    g_pro = fg.Graph()
    g_pro.add_input("x", (4, 32))
    g_pro.add_node("sq", "mul", ("x", "x"))
    g_pro.add_node("s", "sum", ("sq",), {"dim": -1, "keepdim": False})
    g_pro.set_outputs(["sq", "s"])
    k_pro = fg.fuse_reductions(g_pro).kernels[0]
    wgsl_pro = fg.emit_reduction_wgsl(k_pro)
    check.that(
        "params.out0_off" in wgsl_pro and "params.out1_off" in wgsl_pro,
        "prologue output + reduction output must emit both out0_off and out1_off stores",
    )


@case("worked example on GPU: fused RMSNorm (2, 3, 128) in 1 GPU dispatch", public=True, requires="webgpu")
def worked_example_rmsnorm_gpu(ctx):
    # Catches no_strided_loop, missing_workgroup_barrier, scalar_and_full_epi_mixed
    fg = ctx.solution
    torch.manual_seed(0)
    x = torch.randn(2, 3, 128)
    mod = _RMSNorm(128)
    with torch.no_grad():
        ref = mod(x).numpy()

    g, weights = fg.from_fx(mod, x)
    plan = fg.fuse_reductions(g)
    check.equal(len(plan.kernels), 1, label="RMSNorm kernel count")
    k = plan.kernels[0]

    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)
    w_name = next(iter(weights))
    wgsl = fg.emit_reduction_wgsl(k)
    p_bytes, wg = fg.pack_reduction_params(k, ap.offsets, {w_name: 0})

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    x_off = ap.offsets["x"] // 4
    arena[x_off : x_off + x.numel()] = x.numpy().reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, weights[w_name], p_bytes, wg)

    check.equal(len(dispatches), 1, label="RMSNorm executes in 1 GPU dispatch")
    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")

    out_off = ap.offsets[plan.outputs[0]] // 4
    got = out_arena[out_off : out_off + x.numel()].reshape(x.shape)
    check.allclose(got, ref, rtol=1e-4, atol=1e-5, label="RMSNorm GPU output vs PyTorch")


@case("GPU: extreme-logit Softmax (2, 3, 150) runs stably in 2 GPU dispatches", requires="webgpu")
def gpu_softmax_extreme_logits(ctx):
    # Catches amax_init_zero, no_strided_loop, missing_full_epi_recompute, missing_workgroup_barrier
    fg = ctx.solution
    logits = torch.from_numpy(ctx.randn(2, 3, 150, scale=60.0))
    # Force one row to be strictly negative (between -200 and -50) to catch amax_init_zero
    logits[1, 2, :] = -120.0 + torch.linspace(-40.0, 20.0, 150)
    with torch.no_grad():
        ref = F.softmax(logits, dim=-1).numpy()

    g, _ = fg.from_fx(_Softmax(), logits)
    plan = fg.fuse_reductions(g)
    check.equal(len(plan.kernels), 2, label="Softmax kernel count")
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    z_off = ap.offsets["z"] // 4
    arena[z_off : z_off + logits.numel()] = logits.numpy().reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        for ks in plan.kernels:
            ws = fg.emit_reduction_wgsl(ks)
            ps, wgs = fg.pack_reduction_params(ks, ap.offsets, {})
            arena = fg.run_wgsl_kernel(ws, arena, np.zeros(4, dtype=np.float32), ps, wgs)

    check.equal(len(dispatches), 2, label="Softmax executes in 2 GPU dispatches")
    check.at_most("gpu_dispatches", len(dispatches), 2, unit="dispatches")

    o_off = ap.offsets[plan.outputs[0]] // 4
    got = arena[o_off : o_off + logits.numel()].reshape(logits.shape)
    check.finite(got, label="Softmax GPU output finite")
    check.allclose(got, ref, rtol=1e-4, atol=1e-5, label="Softmax GPU output vs PyTorch")


@case("GPU: all-negative amax on short rows (reduce_size=13 < 64) returns true negative max", requires="webgpu")
def gpu_all_negative_amax_short(ctx):
    # Catches amax_init_zero
    fg = ctx.solution
    x = -10.0 - np.abs(ctx.randn(4, 13, scale=5.0))
    g = fg.Graph()
    g.add_input("x", x.shape)
    g.add_node("m", "amax", ("x",), {"dim": -1, "keepdim": False})
    g.set_outputs(["m"])

    plan = fg.fuse_reductions(g)
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    wgsl = fg.emit_reduction_wgsl(k)
    p_bytes, wg = fg.pack_reduction_params(k, ap.offsets)
    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)

    out_arena = fg.run_wgsl_kernel(wgsl, arena, np.zeros(4, dtype=np.float32), p_bytes, wg)
    got = out_arena[ap.offsets["m"] // 4 : ap.offsets["m"] // 4 + 4]
    check.allclose(got, x.max(axis=-1), rtol=1e-5, atol=1e-6, label="all-negative amax output")


@case("GPU: non-last-axis reduction (2, 9, 5) along dim=1 and full reduction dim=None", requires="webgpu")
def gpu_non_last_axis_and_full_reduce(ctx):
    # Catches wrong_workgroup_grid, no_strided_loop
    fg = ctx.solution
    # Part 1: non-last-axis dim=1 with inner_size=5
    x = ctx.randn(2, 9, 5)
    g = fg.Graph()
    g.add_input("x", x.shape)
    g.add_node("s", "sum", ("x",), {"dim": 1, "keepdim": False})
    g.set_outputs(["s"])

    plan = fg.fuse_reductions(g)
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)
    wgsl = fg.emit_reduction_wgsl(k)
    p_bytes, wg = fg.pack_reduction_params(k, ap.offsets)
    check.equal(wg, (10, 1, 1), label="dim=1 workgroups")

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)
    out_arena = fg.run_wgsl_kernel(wgsl, arena, np.zeros(4, dtype=np.float32), p_bytes, wg)
    got = out_arena[ap.offsets["s"] // 4 : ap.offsets["s"] // 4 + 10].reshape(2, 5)
    check.allclose(got, x.sum(axis=1), rtol=1e-4, atol=1e-5, label="dim=1 sum output")

    # Part 2: full reduction dim=None over 200 elements with prologue and scalar epilogue
    y = ctx.randn(200)
    g2 = fg.Graph()
    g2.add_input("y", y.shape)
    g2.add_const("inv_n", 1.0 / 200.0)
    g2.add_node("sq", "mul", ("y", "y"))
    g2.add_node("tot", "sum", ("sq",), {"dim": None, "keepdim": True})
    g2.add_node("mse", "mul", ("tot", "inv_n"))
    g2.set_outputs(["mse"])

    plan2 = fg.fuse_reductions(g2)
    check.equal(len(plan2.kernels), 1, label="full reduction + prologue + scalar epilogue = 1 kernel")
    k2 = plan2.kernels[0]
    liv2 = fg.compute_liveness(plan2)
    ap2 = fg.plan_arena(liv2, align=256)
    wgsl2 = fg.emit_reduction_wgsl(k2)
    p2, wg2 = fg.pack_reduction_params(k2, ap2.offsets)
    check.equal(wg2, (1, 1, 1), label="full reduction uses 1 workgroup")

    arena2 = np.zeros(ap2.total_bytes // 4, dtype=np.float32)
    arena2[ap2.offsets["y"] // 4 : ap2.offsets["y"] // 4 + y.size] = y.reshape(-1)
    out2 = fg.run_wgsl_kernel(wgsl2, arena2, np.zeros(4, dtype=np.float32), p2, wg2)
    got_mse = float(out2[ap2.offsets["mse"] // 4])
    expected_mse = float(np.mean(y * y))
    check.allclose(np.array([got_mse], dtype=np.float32), np.array([expected_mse], dtype=np.float32), rtol=1e-4, atol=1e-5, label="full reduction MSE")


@case("GPU: scalar epilogue with external row bias and saved prologue output", requires="webgpu")
def gpu_scalar_ext_and_prologue_output(ctx):
    fg = ctx.solution

    # 1. scalar_epi consuming an external scalar-shaped operand: sum(x, dim=-1) + bias_row
    x = ctx.randn(4, 37)
    bias_row = ctx.randn(4)
    g1 = fg.Graph()
    g1.add_input("x", x.shape)
    g1.add_input("bias_row", bias_row.shape)
    g1.add_node("s", "sum", ("x",), {"dim": -1, "keepdim": False})
    g1.add_node("out", "add", ("s", "bias_row"))
    g1.set_outputs(["out"])

    plan1 = fg.fuse_reductions(g1)
    check.equal(len(plan1.kernels), 1, label="sum + bias_row fuses into 1 reduction kernel")
    k1 = plan1.kernels[0]
    ap1 = fg.plan_arena(fg.compute_liveness(plan1), align=256)
    wgsl1 = fg.emit_reduction_wgsl(k1)
    p1, wg1 = fg.pack_reduction_params(k1, ap1.offsets)
    arena1 = np.zeros(ap1.total_bytes // 4, dtype=np.float32)
    arena1[ap1.offsets["x"] // 4 : ap1.offsets["x"] // 4 + x.size] = x.reshape(-1)
    arena1[ap1.offsets["bias_row"] // 4 : ap1.offsets["bias_row"] // 4 + bias_row.size] = bias_row
    out1 = fg.run_wgsl_kernel(wgsl1, arena1, np.zeros(4, dtype=np.float32), p1, wg1)
    got1 = out1[ap1.offsets["out"] // 4 : ap1.offsets["out"] // 4 + 4]
    check.allclose(got1, x.sum(axis=-1) + bias_row, rtol=1e-4, atol=1e-5, label="scalar_epi external bias_row")

    # 2. Prologue node also listed in kernel.outputs
    x2 = ctx.randn(3, 29)
    g2 = fg.Graph()
    g2.add_input("x", x2.shape)
    g2.add_node("sq", "mul", ("x", "x"))
    g2.add_node("s", "sum", ("sq",), {"dim": -1, "keepdim": False})
    g2.set_outputs(["sq", "s"])

    plan2 = fg.fuse_reductions(g2)
    check.equal(len(plan2.kernels), 1, label="prologue output + sum fuses into 1 reduction kernel")
    k2 = plan2.kernels[0]
    ap2 = fg.plan_arena(fg.compute_liveness(plan2), align=256)
    wgsl2 = fg.emit_reduction_wgsl(k2)
    p2, wg2 = fg.pack_reduction_params(k2, ap2.offsets)
    arena2 = np.zeros(ap2.total_bytes // 4, dtype=np.float32)
    arena2[ap2.offsets["x"] // 4 : ap2.offsets["x"] // 4 + x2.size] = x2.reshape(-1)
    out2 = fg.run_wgsl_kernel(wgsl2, arena2, np.zeros(4, dtype=np.float32), p2, wg2)
    got_sq = out2[ap2.offsets["sq"] // 4 : ap2.offsets["sq"] // 4 + x2.size].reshape(x2.shape)
    got_s = out2[ap2.offsets["s"] // 4 : ap2.offsets["s"] // 4 + 3]
    check.allclose(got_sq, x2 * x2, rtol=1e-4, atol=1e-5, label="saved prologue sq output")
    check.allclose(got_s, (x2 * x2).sum(axis=-1), rtol=1e-4, atol=1e-5, label="reduction sum output")
