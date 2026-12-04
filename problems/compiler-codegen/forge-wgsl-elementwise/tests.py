"""Tests for forge-wgsl-elementwise, a lesson of the chain `forge`."""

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


def _build_worked_example_graph(fg):
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_input("b", (4,), is_weight=True)
    g.add_const("two", 2.0)
    g.add_node("sq", "pow", ("x", "two"))
    g.add_node("s", "add", ("sq", "b"))
    g.add_node("y", "silu", ("s",))
    g.add_node("z", "tanh", ("s",))
    g.set_outputs(["y", "z"])
    return g


@case("CPU: _wgsl_op_expr emits safe math helpers, WGSL select order, and rejects unsupported ops", public=True)
def cpu_wgsl_op_expr(ctx):
    # Catches swapped_where_select, raw_pow_nan_negative
    fg = ctx.solution
    emap = {"c": "v_c", "a": "v_a", "b": "v_b"}

    # Unary ops
    check.equal(fg._wgsl_op_expr(fg.Node("n", "neg", ("a",)), emap), "(-(v_a))", label="neg")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "exp", ("a",)), emap), "exp(v_a)", label="exp")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "log", ("a",)), emap), "log(v_a)", label="log")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "sqrt", ("a",)), emap), "sqrt(v_a)", label="sqrt")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "rsqrt", ("a",)), emap), "forge_rsqrt(v_a)", label="rsqrt")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "silu", ("a",)), emap), "forge_silu(v_a)", label="silu")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "relu", ("a",)), emap), "forge_relu(v_a)", label="relu")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "tanh", ("a",)), emap), "forge_tanh(v_a)", label="tanh")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "contiguous", ("a",)), emap), "v_a", label="contiguous")

    # Binary ops including safe forge_pow
    pow_expr = fg._wgsl_op_expr(fg.Node("n", "pow", ("a", "b")), emap)
    check.that(
        "forge_pow" in pow_expr,
        f"pow must call forge_pow(a, b) for negative-base safety, got {pow_expr!r}",
    )
    check.equal(fg._wgsl_op_expr(fg.Node("n", "add", ("a", "b")), emap), "(v_a + v_b)", label="add")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "sub", ("a", "b")), emap), "(v_a - v_b)", label="sub")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "mul", ("a", "b")), emap), "(v_a * v_b)", label="mul")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "div", ("a", "b")), emap), "(v_a / v_b)", label="div")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "gt", ("a", "b")), emap), "(v_a > v_b)", label="gt")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "lt", ("a", "b")), emap), "(v_a < v_b)", label="lt")
    check.equal(fg._wgsl_op_expr(fg.Node("n", "eq", ("a", "b")), emap), "(v_a == v_b)", label="eq")

    # WGSL select(false_val, true_val, cond) order!
    where_expr = fg._wgsl_op_expr(fg.Node("n", "where", ("c", "a", "b")), emap)
    m = re.match(r"^\s*select\(\s*([^,]+?)\s*,\s*([^,]+?)\s*,\s*([^)]+?)\s*\)\s*$", where_expr)
    check.that(m is not None, f"where must emit select(false_val, true_val, cond), got {where_expr!r}")
    check.equal(
        (m.group(1), m.group(2), m.group(3)),
        ("v_b", "v_a", "v_c"),
        label="WGSL select(false_val, true_val, cond) argument order",
    )

    check.raises(
        fg.GraphError,
        fg._wgsl_op_expr,
        fg.Node("n", "matmul", ("a", "b")),
        emap,
        label="unsupported op raises GraphError",
    )


@case("CPU: WGSL emission structure, 16-byte uniform packing, element offsets, and workgroup sizing", public=True)
def cpu_emit_and_pack_contract(ctx):
    # Catches byte_offsets_not_elem, no_uniform_padding, missing_bounds_guard, wrong_workgroup_count, raw_pow_nan_negative
    fg = ctx.solution
    g = _build_worked_example_graph(fg)
    plan = fg.fuse_elementwise(g)
    k = plan.kernels[0]

    wgsl = fg.emit_elementwise_wgsl(k)
    check.that(
        "@group(0) @binding(0) var<storage, read_write> arena: array<f32>;" in wgsl,
        "WGSL must bind single read_write arena at binding(0)",
    )
    check.that(
        "@group(0) @binding(1) var<storage, read> weights: array<f32>;" in wgsl,
        "WGSL must bind read-only weights at binding(1)",
    )
    check.that(
        "@group(0) @binding(2) var<uniform> params: Params;" in wgsl,
        "WGSL must bind uniform params at binding(2)",
    )
    check.that("fn forge_pow(" in wgsl and "forge_pow(" in wgsl.split("fn main")[1], "WGSL main must use forge_pow")
    check.that("@workgroup_size(256)" in wgsl, "WGSL must declare @workgroup_size(256)")
    check.that(
        bool(re.search(r"if\s*\(\s*(?:idx|gid\.x)\s*>=\s*params\.numel\s*\)", wgsl)),
        "WGSL main must guard out-of-bounds threads with if (idx >= params.numel)",
    )

    # Missing output offset raises GraphError when offsets is passed
    check.raises(
        fg.GraphError,
        fg.emit_elementwise_wgsl,
        k,
        {"x": 0, "y": 256},
        label="emit_elementwise_wgsl with missing output offset",
    )

    # Worked example parameter packing
    p_bytes, wg = fg.pack_elementwise_params(k, {"x": 0, "y": 256, "z": 512}, {"b": 0})
    check.equal(len(p_bytes) % 16, 0, label="params_bytes 16-byte aligned")
    check.equal(len(p_bytes), 32, label="worked example params byte length")
    words = struct.unpack(f"<{len(p_bytes) // 4}I", p_bytes)
    check.equal(words, (12, 0, 0, 1, 4, 1, 64, 128), label="worked example packed u32 words")
    check.equal(wg, (1, 1, 1), label="worked example workgroup grid")

    # Non-multiple of 256 (numel = 600) -> needs 3 workgroups and 16-byte padding on odd field count
    g2 = fg.Graph()
    g2.add_input("a", (24, 25))
    g2.add_node("out", "relu", ("a",))
    g2.set_outputs(["out"])
    k2 = fg.fuse_elementwise(g2).kernels[0]
    p2, wg2 = fg.pack_elementwise_params(k2, {"a": 256, "out": 4096})
    check.that(len(p2) > 0 and len(p2) % 16 == 0, f"params_bytes must be 16-byte aligned, got {len(p2)} bytes")
    w2 = struct.unpack(f"<{len(p2) // 4}I", p2)
    check.equal(w2[:3], (600, 64, 1024), label="element offsets (byte_off // 4) for a and out")
    check.equal(wg2, (3, 1, 1), label="ceiling division workgroups for numel=600")
    check.at_most("workgroups_x", wg2[0], 3, unit="workgroups")


@case("worked example on GPU: multi-output x^2 + b -> (silu, tanh) in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    # Catches raw_pow_nan_negative, byte_offsets_not_elem, no_uniform_padding, missing_bounds_guard
    fg = ctx.solution
    g = _build_worked_example_graph(fg)
    plan = fg.fuse_elementwise(g)
    k = plan.kernels[0]

    wgsl = fg.emit_elementwise_wgsl(k)
    p_bytes, wg = fg.pack_elementwise_params(k, {"x": 0, "y": 256, "z": 512}, {"b": 0})

    x = np.array(
        [[-2.0, -1.0, 0.5, 2.0], [1.0, -3.0, 0.0, 4.0], [0.5, 1.5, -0.5, 3.0]],
        dtype=np.float32,
    )
    b = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    arena = np.full(256, -777.0, dtype=np.float32)
    arena[:12] = x.reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, b, p_bytes, wg)

    check.equal(len(dispatches), 1, label="single GPU dispatch for fused multi-output kernel")
    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")

    y_gpu = out_arena[64 : 64 + 12].reshape(3, 4)
    z_gpu = out_arena[128 : 128 + 12].reshape(3, 4)
    y_ref, z_ref = fg.eval_plan(plan, {"x": x, "b": b})
    check.allclose(y_gpu, y_ref, rtol=1e-4, atol=1e-5, label="worked example y (silu)")
    check.allclose(z_gpu, z_ref, rtol=1e-4, atol=1e-5, label="worked example z (tanh)")
    # Sentinel past y and z must remain untouched (proves bounds check worked)
    check.allclose(
        out_arena[64 + 12 : 128],
        np.full(52, -777.0, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
        label="sentinel bytes after y untouched",
    )
    check.allclose(
        out_arena[128 + 12 :],
        np.full(116, -777.0, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
        label="sentinel bytes after z untouched",
    )


@case("GPU: comparisons, where (select order), bool input/const, and bool storage round-trip", requires="webgpu")
def gpu_comparisons_and_where(ctx):
    # Catches swapped_where_select and missing bool input/const WGSL typing
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("a", (3, 5))
    g.add_input("b", (3, 5))
    g.add_input("mask", (3, 5), dtype="bool")
    g.add_const("use_masked", True, dtype="bool")
    g.add_node("gt_ab", "gt", ("a", "b"))
    g.add_node("picked", "where", ("gt_ab", "a", "b"))
    g.add_node("masked", "where", ("mask", "picked", "b"))
    g.add_node("final", "where", ("use_masked", "masked", "a"))
    g.set_outputs(["picked", "gt_ab", "final"])

    plan = fg.fuse_elementwise(g)
    k = plan.kernels[0]
    wgsl = fg.emit_elementwise_wgsl(k)
    offs = {"a": 0, "b": 256, "mask": 512, "picked": 768, "gt_ab": 1024, "final": 1280}
    p_bytes, wg = fg.pack_elementwise_params(k, offs)

    a = ctx.randn(3, 5)
    b = ctx.randn(3, 5)
    mask = a > 0.0
    arena = np.zeros(384, dtype=np.float32)
    arena[:15] = a.reshape(-1)
    arena[64 : 64 + 15] = b.reshape(-1)
    arena[128 : 128 + 15] = mask.astype(np.float32).reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, np.zeros(0, dtype=np.float32), p_bytes, wg)

    check.equal(len(dispatches), 1, label="single GPU dispatch for where + bool input/const/output")
    picked_gpu = out_arena[192 : 192 + 15].reshape(3, 5)
    mask_gpu = out_arena[256 : 256 + 15].reshape(3, 5)
    final_gpu = out_arena[320 : 320 + 15].reshape(3, 5)
    expected_picked = np.where(a > b, a, b)
    expected_final = np.where(mask, expected_picked, b)
    check.allclose(picked_gpu, expected_picked, rtol=1e-5, atol=1e-6, label="where output")
    check.allclose(mask_gpu, (a > b).astype(np.float32), rtol=0.0, atol=0.0, label="bool output stored as 0.0/1.0")
    check.allclose(final_gpu, expected_final, rtol=1e-5, atol=1e-6, label="bool input + bool const where output")


@case("GPU: permuted, sliced, and broadcast strided views with extreme tanh values", requires="webgpu")
def gpu_strided_views_and_safe_math(ctx):
    # Catches raw_pow_nan_negative, byte_offsets_not_elem
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 5, 4))
    g.add_input("w", (2, 4), is_weight=True)
    g.add_const("c_two", 2.0)
    g.add_const("c_eps", 1e-3)
    g.add_node("xs", "slice", ("x",), {"starts": (1, 1, 0), "stops": (3, 5, 4), "steps": (1, 2, 1)})
    g.add_node("xp", "permute", ("xs",), {"dims": (0, 2, 1)})  # (2, 4, 2)
    g.add_node("wp", "permute", ("w",), {"dims": (1, 0)})  # (4, 2) -> broadcasts to (2, 4, 2)
    g.add_node("sq", "pow", ("xp", "c_two"))
    g.add_node("pos", "add", ("sq", "c_eps"))
    g.add_node("inv", "rsqrt", ("pos",))
    g.add_node("scaled", "mul", ("inv", "wp"))
    g.add_node("out", "tanh", ("scaled",))
    g.set_outputs(["out"])

    plan = fg.fuse_elementwise(g)
    check.equal(len(plan.kernels), 1, label="all ops + views fuse into 1 kernel")
    k = plan.kernels[0]
    liv = fg.compute_liveness(plan)
    ap = fg.plan_arena(liv, align=256)

    x = ctx.randn(3, 5, 4, scale=30.0)
    w = ctx.randn(2, 4, scale=50.0)
    wgsl = fg.emit_elementwise_wgsl(k)
    p_bytes, wg = fg.pack_elementwise_params(k, ap.offsets, {"w": 0})
    arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
    arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, w.reshape(-1), p_bytes, wg)

    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")
    out_off = ap.offsets["out"] // 4
    got = out_arena[out_off : out_off + 16].reshape(2, 4, 2)
    expected = fg.eval_plan(plan, {"x": x, "w": w})[0]
    check.finite(got, label="strided safe-math output finite")
    check.allclose(got, expected, rtol=1e-4, atol=1e-5, label="strided views + safe math output")


@case("GPU: deep 8-op chain on numel=600 (3 workgroups) runs in 1 dispatch without tail clobber", requires="webgpu")
def gpu_multi_workgroup_deep_chain(ctx):
    # Catches wrong_workgroup_count, missing_bounds_guard, byte_offsets_not_elem
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (24, 25))
    g.add_input("y", (24, 25))
    g.add_const("half", 0.5)
    g.add_node("n0", "add", ("x", "y"))
    g.add_node("n1", "sub", ("n0", "half"))
    g.add_node("n2", "silu", ("n1",))
    g.add_node("n3", "relu", ("n0",))
    g.add_node("n4", "add", ("n2", "n3"))
    g.add_node("n5", "mul", ("n4", "half"))
    g.add_node("n6", "neg", ("n5",))
    g.add_node("out", "exp", ("n6",))
    g.set_outputs(["out"])

    plan = fg.fuse_elementwise(g)
    check.equal(len(plan.kernels), 1, label="8-op DAG fuses into 1 kernel")
    k = plan.kernels[0]

    x = ctx.randn(24, 25, scale=0.8)
    y = ctx.randn(24, 25, scale=0.8)
    offs = {"x": 0, "y": 2560, "out": 5120}
    wgsl = fg.emit_elementwise_wgsl(k)
    p_bytes, wg = fg.pack_elementwise_params(k, offs)
    check.equal(wg, (3, 1, 1), label="3 workgroups for numel=600")

    arena = np.full(2048, -999.0, dtype=np.float32)
    arena[:600] = x.reshape(-1)
    arena[640 : 640 + 600] = y.reshape(-1)

    with _count_gpu_dispatches(fg) as dispatches:
        out_arena = fg.run_wgsl_kernel(wgsl, arena, np.zeros(0, dtype=np.float32), p_bytes, wg)

    check.equal(len(dispatches), 1, label="1 GPU dispatch for 8-op chain")
    check.at_most("gpu_dispatches", len(dispatches), 1, unit="dispatches")
    got = out_arena[1280 : 1280 + 600].reshape(24, 25)
    expected = fg.eval_plan(plan, {"x": x, "y": y})[0]
    check.allclose(got, expected, rtol=1e-4, atol=1e-5, label="deep chain 600 elements")
    check.allclose(
        out_arena[1280 + 600 :],
        np.full(168, -999.0, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
        label="tail sentinel after 600 elements untouched",
    )
