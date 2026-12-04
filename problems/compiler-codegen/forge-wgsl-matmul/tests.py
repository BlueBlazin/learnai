"""Tests for forge-wgsl-matmul, a lesson of the chain `forge`."""

import re
import struct
from contextlib import contextmanager

import numpy as np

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


def _build_worked_example(fg):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((19, 25)).astype(np.float32)
    w = rng.standard_normal((21, 25)).astype(np.float32)
    b = rng.standard_normal((21,)).astype(np.float32)
    res = rng.standard_normal((19, 21)).astype(np.float32)

    g = fg.Graph()
    g.add_input("x", x.shape)
    g.add_input("res", res.shape)
    g.add_input("w", w.shape, is_weight=True)
    g.add_input("b", b.shape, is_weight=True)
    g.add_node("wt", "permute", ("w",), {"dims": (1, 0)})
    g.add_node("mm", "matmul", ("x", "wt"))
    g.add_node("ab", "add", ("mm", "b"))
    g.add_node("act", "silu", ("ab",))
    g.add_node("out", "add", ("act", "res"))
    g.set_outputs(["out"])
    return g, {"x": x, "res": res, "w": w, "b": b}


@case("CPU: extract matmul/epilogue, tiled WGSL structure, strides, barriers, and 3-D grid packing", public=True)
def cpu_extract_wgsl_and_pack(ctx):
    # Catches swapped_gx_gy, no_zero_pad_oob, missing_second_barrier,
    # ignores_b_strides, drops_batch_z, missing_epilogue_emit
    fg = ctx.solution
    g, data = _build_worked_example(fg)
    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 1, label="fused matmul + epilogue kernel count")
    k = plan.kernels[0]

    mm_name, epi = fg._extract_matmul_and_epilogue(k)
    check.equal(mm_name, "mm", label="matmul node name")
    check.equal(epi, ["ab", "act", "out"], label="epilogue node order")

    # Reject non-matmul kernel
    g_ew = fg.Graph()
    g_ew.add_input("a", (4, 4))
    g_ew.add_node("r", "relu", ("a",))
    g_ew.set_outputs(["r"])
    k_ew = fg.fuse_elementwise(g_ew).kernels[0]
    check.raises(
        fg.GraphError,
        fg._extract_matmul_and_epilogue,
        k_ew,
        label="_extract_matmul_and_epilogue on non-matmul kernel",
    )

    wgsl = fg.emit_matmul_wgsl(k)
    check.that(
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;" in wgsl
        and "@group(0) @binding(1) var<storage, read> weights: array<f32>;" in wgsl
        and "@group(0) @binding(2) var<uniform> params: Params;" in wgsl,
        "matmul WGSL must use the 3-binding single-arena contract",
    )
    check.that(
        wgsl.count("var<workgroup>") >= 2,
        "matmul WGSL must allocate two var<workgroup> tiles (tile_a and tile_b)",
    )
    check.that(
        bool(re.search(r"@workgroup_size\(\s*16\s*,\s*16\s*,\s*1\s*\)", wgsl)),
        "matmul WGSL must declare @workgroup_size(16, 16, 1)",
    )
    check.that(
        wgsl.count("workgroupBarrier()") >= 2,
        f"tiled GEMM loop requires 2 workgroupBarrier() calls, found {wgsl.count('workgroupBarrier()')}",
    )
    check.that(
        "params.a_rs" in wgsl and "params.a_cs" in wgsl and "params.b_rs" in wgsl and "params.b_cs" in wgsl,
        "matmul WGSL must index A and B using dynamic strides (a_rs, a_cs, b_rs, b_cs)",
    )
    main_body = wgsl.split("fn main")[1]
    zero_init_pat = r"=\s*(?:0(?:\.0*)?f?|f32\(\s*0(?:\.0*)?f?\s*\))\s*;"
    check.that(
        len(re.findall(zero_init_pat, main_body)) >= 3,
        "tiled GEMM main must initialize acc and zero-pad out-of-bounds tile_a and tile_b loads to float zero",
    )
    check.that(
        "forge_silu(" in main_body,
        "matmul WGSL main must emit fused epilogue ops (forge_silu missing)",
    )
    check.raises(
        fg.GraphError,
        fg.emit_matmul_wgsl,
        k,
        {},
        label="emit_matmul_wgsl with missing output offset",
    )

    # Worked example parameter packing
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)
    w_off = 0
    b_off = fg.align_up(data["w"].nbytes, 256)
    p_bytes, wg = fg.pack_matmul_params(k, ap.offsets, {"w": w_off, "b": b_off})
    check.equal(len(p_bytes) % 16, 0, label="worked example params 16-byte aligned")
    words = struct.unpack(f"<{len(p_bytes) // 4}I", p_bytes)
    check.equal(
        words[:14],
        (19, 21, 25, 1, 0, 0, 0, 25, 1, 0, 0, 0, 1, 25),
        label="worked example 14 geometry words (including transposed b_rs=1, b_cs=25)",
    )
    check.equal(wg, (2, 2, 1), label="worked example workgroups (2, 2, 1)")

    # Asymmetric rectangular (M=19, N=37, K=12) -> gx=ceil(37/16)=3, gy=ceil(19/16)=2, gz=1
    g_rect = fg.Graph()
    g_rect.add_input("a", (19, 12))
    g_rect.add_input("b", (12, 37))
    g_rect.add_node("c", "matmul", ("a", "b"))
    g_rect.set_outputs(["c"])
    k_rect = fg.build_fused_plan(g_rect).kernels[0]
    p_rect, wg_rect = fg.pack_matmul_params(k_rect, {"a": 0, "b": 1024, "c": 4096})
    check.equal(len(p_rect) % 16, 0, label="rectangular params 16-byte aligned")
    check.equal(wg_rect, (3, 2, 1), label="asymmetric grid (gx=ceil(N/16)=3, gy=ceil(M/16)=2, gz=1)")

    # Batched 4-D (2, 4, 19, 16) @ (2, 4, 16, 19) -> batch_count = 8 -> gz = 8
    g_4d = fg.Graph()
    g_4d.add_input("q", (2, 4, 19, 16))
    g_4d.add_input("k", (2, 4, 16, 19))
    g_4d.add_node("s", "matmul", ("q", "k"))
    g_4d.set_outputs(["s"])
    k_4d = fg.build_fused_plan(g_4d).kernels[0]
    p_4d, wg_4d = fg.pack_matmul_params(k_4d, {"q": 0, "k": 16384, "s": 32768})
    check.equal(len(p_4d) % 16, 0, label="4-D batched params 16-byte aligned")
    check.equal(wg_4d, (2, 2, 8), label="4-D batched grid gz == batch_count == 8")
    check.at_most("workgroups_z", wg_4d[2], 8, unit="workgroups")

    # Weight A (is_weight=True) + multi-output epilogue + bool comparison output
    g_wmb = fg.Graph()
    g_wmb.add_input("a", (17, 19), is_weight=True)
    g_wmb.add_input("b", (19, 15))
    g_wmb.add_const("zero", 0.0)
    g_wmb.add_node("mm", "matmul", ("a", "b"))
    g_wmb.add_node("act", "relu", ("mm",))
    g_wmb.add_node("pos", "gt", ("mm", "zero"))
    g_wmb.set_outputs(["act", "pos"])
    plan_wmb = fg.build_fused_plan(g_wmb)
    check.equal(len(plan_wmb.kernels), 1, label="weight A + multi-output bool epilogue = 1 kernel")
    k_wmb = plan_wmb.kernels[0]
    wgsl_wmb = fg.emit_matmul_wgsl(k_wmb)
    check.that(
        "weights[a_base" in wgsl_wmb,
        "matmul WGSL must load A from weights buffer when A is_weight=True",
    )
    check.that(
        "params.out0_off" in wgsl_wmb and "params.out1_off" in wgsl_wmb,
        "matmul WGSL must emit stores for all fused epilogue outputs (out0_off and out1_off)",
    )
    check.that(
        "select(0.0, 1.0," in wgsl_wmb or "select(0.0f, 1.0f," in wgsl_wmb or "f32(" in wgsl_wmb,
        "matmul WGSL must encode bool epilogue outputs to f32 (0.0/1.0)",
    )


@case("worked example on GPU: non-multiple (19x25 @ 25x21) + bias + silu + residual in 1 dispatch", public=True, requires="webgpu")
def worked_example_matmul_gpu(ctx):
    # Catches no_zero_pad_oob, ignores_b_strides, missing_epilogue_emit, missing_second_barrier
    fg = ctx.solution
    g, data = _build_worked_example(fg)
    plan = fg.build_fused_plan(g)
    k = plan.kernels[0]

    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)
    w_off = 0
    b_off = fg.align_up(data["w"].nbytes, 256)
    w_blob = np.zeros((b_off + fg.align_up(data["b"].nbytes, 256)) // 4, dtype=np.float32)
    w_blob[: data["w"].size] = data["w"].reshape(-1)
    w_blob[b_off // 4 : b_off // 4 + data["b"].size] = data["b"].reshape(-1)

    wgsl = fg.emit_matmul_wgsl(k)
    p_bytes, wg = fg.pack_matmul_params(k, ap.offsets, {"w": w_off, "b": b_off})

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + data["x"].size] = data["x"].reshape(-1)
    arena[ap.offsets["res"] // 4 : ap.offsets["res"] // 4 + data["res"].size] = data["res"].reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, w_blob, p_bytes, wg)

    check.equal(len(dispatches), 1, label="fused matmul + epilogue executes in 1 GPU dispatch")
    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")

    got = out_arena[ap.offsets["out"] // 4 : ap.offsets["out"] // 4 + data["res"].size].reshape(data["res"].shape)
    expected = fg.eval_graph(g, data)[0]
    check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="worked example matmul + epilogue GPU output")


@case("GPU: asymmetric rectangular multi-tile GEMM (19x115 @ 115x53) exercises barriers and gx/gy", requires="webgpu")
def gpu_rectangular_multi_tile(ctx):
    # Catches swapped_gx_gy, missing_second_barrier, no_zero_pad_oob
    fg = ctx.solution
    a = ctx.randn(19, 115, scale=0.5)
    b = ctx.randn(115, 53, scale=0.5)

    g = fg.Graph()
    g.add_input("a", a.shape)
    g.add_input("b", b.shape, is_weight=True)
    g.add_node("c", "matmul", ("a", "b"))
    g.add_node("out", "relu", ("c",))
    g.set_outputs(["out"])

    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 1, label="matmul + relu fuses into 1 kernel")
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    wgsl = fg.emit_matmul_wgsl(k)
    p_bytes, wg = fg.pack_matmul_params(k, ap.offsets, {"b": 0})
    check.equal(wg, (4, 2, 1), label="grid for M=19, N=53 is (4, 2, 1)")

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["a"] // 4 : ap.offsets["a"] // 4 + a.size] = a.reshape(-1)
    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, b.reshape(-1), p_bytes, wg)

    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")
    got = out_arena[ap.offsets["out"] // 4 : ap.offsets["out"] // 4 + 19 * 53].reshape(19, 53)
    expected = fg.eval_graph(g, {"a": a, "b": b})[0]
    check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="rectangular multi-tile matmul + relu")


@case("GPU: batched 4-D strided Q @ K^T with scale and sliced causal mask in 1 dispatch", requires="webgpu")
def gpu_batched_4d_qkt_causal(ctx):
    # Catches drops_batch_z, ignores_b_strides, missing_epilogue_emit, no_zero_pad_oob
    fg = ctx.solution
    q_raw = ctx.randn(2, 19, 4, 20, scale=0.5)
    k_raw = ctx.randn(2, 19, 4, 20, scale=0.5)
    causal = np.triu(np.full((32, 32), -1e9, dtype=np.float32), k=1)

    g = fg.Graph()
    g.add_input("q_raw", q_raw.shape)
    g.add_input("k_raw", k_raw.shape)
    g.add_input("causal", causal.shape, is_weight=True)
    g.add_const("scale", 0.25)
    g.add_node("q", "permute", ("q_raw",), {"dims": (0, 2, 1, 3)})  # (2, 4, 19, 20)
    g.add_node("k", "permute", ("k_raw",), {"dims": (0, 2, 3, 1)})  # (2, 4, 20, 19)
    g.add_node("mm", "matmul", ("q", "k"))
    g.add_node("sc", "mul", ("mm", "scale"))
    g.add_node("cs", "slice", ("causal",), {"starts": (0, 0), "stops": (19, 19), "steps": (1, 1)})
    g.add_node("out", "add", ("sc", "cs"))
    g.set_outputs(["out"])

    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 1, label="4-D Q@K^T + scale + sliced causal mask = 1 kernel")
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    wgsl = fg.emit_matmul_wgsl(k)
    p_bytes, wg = fg.pack_matmul_params(k, ap.offsets, {"causal": 0})
    check.equal(wg, (2, 2, 8), label="4-D Q@K^T grid (2, 2, 8)")

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["q_raw"] // 4 : ap.offsets["q_raw"] // 4 + q_raw.size] = q_raw.reshape(-1)
    arena[ap.offsets["k_raw"] // 4 : ap.offsets["k_raw"] // 4 + k_raw.size] = k_raw.reshape(-1)
    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, causal.reshape(-1), p_bytes, wg)

    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")
    out_sz = 2 * 4 * 19 * 19
    got = out_arena[ap.offsets["out"] // 4 : ap.offsets["out"] // 4 + out_sz].reshape(2, 4, 19, 19)
    expected = fg.eval_graph(g, {"q_raw": q_raw, "k_raw": k_raw, "causal": causal})[0]
    check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="batched 4-D Q@K^T + causal mask GPU output")


@case("GPU: 3-D linear layer (2, 7, 33) @ (33, 29) flattened onto 2-D GEMM with tanh epilogue", requires="webgpu")
def gpu_3d_linear_flattened(ctx):
    # Catches swapped_gx_gy, no_zero_pad_oob, missing_epilogue_emit
    fg = ctx.solution
    x = ctx.randn(2, 7, 33, scale=0.4)
    w = ctx.randn(33, 29, scale=0.4)
    b = ctx.randn(29, scale=0.2)

    g = fg.Graph()
    g.add_input("x", x.shape)
    g.add_input("w", w.shape, is_weight=True)
    g.add_input("b", b.shape, is_weight=True)
    g.add_node("mm", "matmul", ("x", "w"))
    g.add_node("ab", "add", ("mm", "b"))
    g.add_node("out", "tanh", ("ab",))
    g.set_outputs(["out"])

    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 1, label="3-D linear + bias + tanh = 1 kernel")
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    w_off = 0
    b_off = fg.align_up(w.nbytes, 256)
    w_blob = np.zeros((b_off + fg.align_up(b.nbytes, 256)) // 4, dtype=np.float32)
    w_blob[: w.size] = w.reshape(-1)
    w_blob[b_off // 4 : b_off // 4 + b.size] = b.reshape(-1)

    wgsl = fg.emit_matmul_wgsl(k)
    p_bytes, wg = fg.pack_matmul_params(k, ap.offsets, {"w": w_off, "b": b_off})
    # Flattened M = 2 * 7 = 14 -> gy = 1, N = 29 -> gx = 2, gz = 1
    check.equal(wg, (2, 1, 1), label="flattened 3-D linear grid (2, 1, 1)")

    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)
    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, w_blob, p_bytes, wg)

    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")
    got = out_arena[ap.offsets["out"] // 4 : ap.offsets["out"] // 4 + 2 * 7 * 29].reshape(2, 7, 29)
    expected = fg.eval_graph(g, {"x": x, "w": w, "b": b})[0]
    check.allclose(got, expected, rtol=1e-4, atol=1e-4, label="3-D flattened linear + tanh GPU output")


@case("GPU: weight A, multi-output epilogue, and bool comparison output in 1 dispatch", requires="webgpu")
def gpu_weight_a_multi_output_bool(ctx):
    fg = ctx.solution
    a = ctx.randn(17, 19, scale=0.5)
    b = ctx.randn(19, 15, scale=0.5)

    g = fg.Graph()
    g.add_input("a", a.shape, is_weight=True)
    g.add_input("b", b.shape)
    g.add_const("zero", 0.0)
    g.add_node("mm", "matmul", ("a", "b"))
    g.add_node("act", "relu", ("mm",))
    g.add_node("pos", "gt", ("mm", "zero"))
    g.set_outputs(["act", "pos"])

    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 1, label="weight A + relu + gt = 1 kernel")
    k = plan.kernels[0]

    # Use explicit 4-byte-per-element arena slots (WGSL arena stores bool outputs as f32 0.0/1.0).
    offs = {"b": 0, "act": 2048, "pos": 4096}
    wgsl = fg.emit_matmul_wgsl(k)
    p_bytes, wg = fg.pack_matmul_params(k, offs, {"a": 0})
    arena = np.zeros(1536, dtype=np.float32)
    arena[offs["b"] // 4 : offs["b"] // 4 + b.size] = b.reshape(-1)
    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, a.reshape(-1), p_bytes, wg)

    check.equal(len(dispatches), 1, label="weight A + multi-output bool executes in 1 GPU dispatch")
    got_act = out_arena[offs["act"] // 4 : offs["act"] // 4 + 17 * 15].reshape(17, 15)
    got_pos = out_arena[offs["pos"] // 4 : offs["pos"] // 4 + 17 * 15].reshape(17, 15)
    exp_act, exp_pos = fg.eval_graph(g, {"a": a, "b": b})
    check.allclose(got_act, exp_act, rtol=1e-4, atol=1e-4, label="weight A matmul relu output")
    check.allclose(got_pos, exp_pos.astype(np.float32), rtol=0.0, atol=0.0, label="weight A matmul bool gt output")
