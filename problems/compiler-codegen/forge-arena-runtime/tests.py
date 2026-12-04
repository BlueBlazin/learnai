"""Tests for forge-arena-runtime, a lesson of the chain `forge`."""

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


class _MLP3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = F.silu(self.fc2(h))
        return x + self.fc3(h)


def _worked_example_setup(fg):
    torch.manual_seed(5)
    mod = _MLP3().eval()
    x = torch.randn(2, 12, 16, dtype=torch.float32)
    with torch.no_grad():
        ref = mod(x).numpy()
    g, weights = fg.from_fx(mod, x)
    plan = fg.build_fused_plan(g)
    return mod, x.numpy(), ref, g, weights, plan


class _FakeBuffer:
    def __init__(self, size: int, usage: int) -> None:
        self.size = int(size)
        self.usage = int(usage)
        self.data = bytearray(self.size)


class _FakeComputePass:
    def __init__(self, log: dict) -> None:
        self._log = log
        self.dispatches: list[tuple[int, int, int]] = []

    def set_pipeline(self, pipeline) -> None:
        pass

    def set_bind_group(self, index: int, bind_group, *args, **kwargs) -> None:
        pass

    def dispatch_workgroups(self, gx: int, gy: int = 1, gz: int = 1) -> None:
        self.dispatches.append((int(gx), int(gy), int(gz)))

    def end(self) -> None:
        self._log["passes"].append(list(self.dispatches))


class _FakeEncoder:
    def __init__(self, log: dict) -> None:
        self._log = log

    def begin_compute_pass(self, **kwargs) -> _FakeComputePass:
        return _FakeComputePass(self._log)

    def finish(self):
        return ("cmdbuf",)


class _FakeQueue:
    def __init__(self, log: dict) -> None:
        self._log = log

    def write_buffer(self, buf: _FakeBuffer, offset: int, data, *args, **kwargs) -> None:
        raw = memoryview(data).tobytes()
        buf.data[offset : offset + len(raw)] = raw

    def read_buffer(self, buf: _FakeBuffer, buffer_offset: int = 0, size: int | None = None) -> bytes:
        self._log["readbacks"] += 1
        end = buf.size if size is None else buffer_offset + int(size)
        return bytes(buf.data[buffer_offset:end])

    def submit(self, command_buffers) -> None:
        self._log["submits"] += len(command_buffers)


class _FakeGPUDevice:
    """Minimal WebGPU device stand-in for headless CPU contract checks."""

    def __init__(self) -> None:
        self.log: dict = {
            "shaders": 0,
            "pipelines": 0,
            "buffers": [],
            "bind_groups": [],
            "passes": [],
            "submits": 0,
            "readbacks": 0,
        }
        self.queue = _FakeQueue(self.log)

    def create_bind_group_layout(self, *, entries, label: str = ""):
        return ("bgl", list(entries))

    def create_pipeline_layout(self, *, bind_group_layouts, label: str = ""):
        return ("pl", list(bind_group_layouts))

    def create_shader_module(self, *, code: str, label: str = "", **kwargs):
        self.log["shaders"] += 1
        return ("shader", code)

    def create_compute_pipeline(self, *, layout, compute, label: str = ""):
        self.log["pipelines"] += 1
        return ("pipeline", self.log["pipelines"], compute["module"][1])

    def create_buffer(self, *, size: int, usage: int, label: str = "", **kwargs) -> _FakeBuffer:
        buf = _FakeBuffer(size, usage)
        self.log["buffers"].append(buf)
        return buf

    def create_buffer_with_data(self, *, data, usage: int, label: str = "") -> _FakeBuffer:
        raw = memoryview(data).tobytes()
        buf = _FakeBuffer(len(raw), usage)
        buf.data[:] = raw
        self.log["buffers"].append(buf)
        return buf

    def create_bind_group(self, *, layout, entries, label: str = ""):
        bg = ("bg", list(entries))
        self.log["bind_groups"].append(bg)
        return bg

    def create_command_encoder(self, *, label: str = "") -> _FakeEncoder:
        return _FakeEncoder(self.log)


@contextmanager
def _instrument_wgpu_device(device):
    """Count compute passes and dispatches per pass on a real wgpu device."""
    log: dict = {"passes": [], "submits": 0}
    orig_cce = device.create_command_encoder
    orig_submit = device.queue.submit

    def wrapped_cce(*args, **kwargs):
        enc = orig_cce(*args, **kwargs)
        orig_bcp = enc.begin_compute_pass

        def wrapped_bcp(*bargs, **bkwargs):
            cp = orig_bcp(*bargs, **bkwargs)
            cur: list[tuple[int, int, int]] = []
            orig_dw = cp.dispatch_workgroups
            orig_end = cp.end

            def wrapped_dw(gx, gy=1, gz=1):
                cur.append((int(gx), int(gy), int(gz)))
                return orig_dw(gx, gy, gz)

            def wrapped_end():
                log["passes"].append(cur)
                return orig_end()

            cp.dispatch_workgroups = wrapped_dw
            cp.end = wrapped_end
            return cp

        enc.begin_compute_pass = wrapped_bcp
        return enc

    def wrapped_submit(cmd_bufs):
        log["submits"] += len(cmd_bufs)
        return orig_submit(cmd_bufs)

    device.create_command_encoder = wrapped_cce
    device.queue.submit = wrapped_submit
    try:
        yield log
    finally:
        device.create_command_encoder = orig_cce
        device.queue.submit = orig_submit


@case("CPU: pipeline cache, 256-byte uniforms, arena reuse, single-pass run, errors, and benchmark iters", public=True)
def cpu_runtime_contract(ctx):
    # Catches no_pipeline_cache, wrong_uniform_stride, always_realloc_arena,
    # separate_compute_passes, benchmark_ignores_iters on headless CI.
    fg = ctx.solution
    _, x_np, _, _, weights, plan = _worked_example_setup(fg)
    dev = _FakeGPUDevice()
    rt = fg.ArenaRuntime(device=dev)

    # 1. Pipeline cache hits return the same pipeline without recompiling
    p1 = rt.get_pipeline("shader_a")
    p2 = rt.get_pipeline("shader_a")
    p3 = rt.get_pipeline("shader_b")
    check.that(p1 is p2, "get_pipeline: cache hit must return the cached pipeline object")
    check.that(p1 is not p3, "get_pipeline: distinct WGSL sources must compile distinct pipelines")
    check.equal(rt.stats.pipelines_compiled, 2, label="pipelines_compiled after 2 unique shaders")
    check.equal(dev.log["pipelines"], 2, label="device create_compute_pipeline calls")

    # 2. Missing weight raises GraphError
    check.raises(
        fg.GraphError,
        rt.compile_plan,
        plan,
        {},
        label="compile_plan with missing weights",
    )

    # 3. Compile worked-example 3-layer MLP (fc1 and fc2 share identical WGSL -> 2 new pipelines)
    rt2 = fg.ArenaRuntime(device=_FakeGPUDevice())
    c1 = rt2.compile_plan(plan, weights)
    check.equal(len(c1.pipelines), 3, label="worked example kernel count")
    check.equal(rt2.stats.pipelines_compiled, 2, label="worked example unique pipelines (fc1/fc2 share WGSL)")
    check.equal(rt2.stats.arena_allocations, 1, label="single static arena allocation")
    check.equal(c1.weight_bytes, 8960, label="256-byte-aligned packed weight_bytes")
    check.that(
        all(off % 256 == 0 for off in c1.weight_offsets.values()),
        f"every weight offset must be 256-byte aligned, got {c1.weight_offsets}",
    )
    check.equal(rt2.stats.arena_bytes, 7680, label="stats.arena_bytes recorded on compile_plan")
    check.equal(rt2.stats.naive_bytes, 9216, label="stats.naive_bytes recorded on compile_plan")
    check.equal(c1.uniform_stride % 256, 0, label="uniform_stride aligned to 256 bytes")
    check.that(
        c1.uniform_stride >= 256,
        f"uniform_stride must be >= 256 bytes, got {c1.uniform_stride}",
    )
    for idx, (_tag, entries) in enumerate(rt2.device.log["bind_groups"]):
        u_entry = next(e for e in entries if e["binding"] == 2)
        off = u_entry["resource"]["offset"]
        check.equal(off % 256, 0, label=f"bind group {idx} uniform offset 256-byte aligned")

    # 4. Recompiling with reused weights_buf and large-enough arena_buf does 0 arena allocs & 0 shader compiles
    c2 = rt2.compile_plan(
        plan,
        weights_buf=c1.weights_buf,
        weight_offsets=c1.weight_offsets,
        weight_bytes=c1.weight_bytes,
        arena_buf=c1.arena_buf,
    )
    check.equal(rt2.stats.pipelines_compiled, 2, label="pipelines_compiled unchanged on cache hit")
    check.equal(rt2.stats.arena_allocations, 1, label="arena_allocations unchanged when reusing arena_buf")
    check.that(c2.arena_buf is c1.arena_buf, "compile_plan must reuse large-enough arena_buf")
    check.that(c2.weights_buf is c1.weights_buf, "compile_plan must reuse supplied weights_buf")

    # 5. Missing runtime input raises GraphError
    check.raises(fg.GraphError, rt2.run, c1, {}, label="run with missing runtime input")

    # 6. run executes all 3 kernels inside ONE compute pass
    rt2.device.log["passes"].clear()
    rt2.device.log["submits"] = 0
    rt2.run(c1, {"x": x_np})
    check.equal(len(rt2.device.log["passes"]), 1, label="compute passes per run()")
    check.equal(len(rt2.device.log["passes"][0]), 3, label="dispatches inside single compute pass")
    check.equal(rt2.stats.dispatches, 3, label="stats.dispatches after 1 run")
    check.equal(rt2.stats.runs, 1, label="stats.runs after 1 run")

    # 7. Bool output readback converts float32 buffer bytes back to bool dtype
    g_bool = fg.Graph()
    g_bool.add_input("a", (2, 3))
    g_bool.add_input("b", (2, 3))
    g_bool.add_node("gt", "gt", ("a", "b"))
    g_bool.set_outputs(["gt"])
    c_bool = rt2.compile_plan(fg.build_fused_plan(g_bool))
    out_bool = rt2.run(
        c_bool,
        {"a": np.zeros((2, 3), dtype=np.float32), "b": np.zeros((2, 3), dtype=np.float32)},
    )[0]
    check.that(
        out_bool.dtype == np.bool_,
        f"run: bool graph output must have dtype bool, got {out_bool.dtype}",
    )

    # 8. benchmark executes warmup runs + iters*3 dispatches in one timed pass and syncs via read_buffer
    rt2.device.log["passes"].clear()
    rt2.device.log["readbacks"] = 0
    _, mean_ms = rt2.benchmark(c1, {"x": x_np}, warmup=2, iters=5)
    check.that(mean_ms > 0.0, f"benchmark mean_ms must be positive, got {mean_ms}")
    # 2 warmup passes (3 dispatches each) + 1 timed pass (5 * 3 = 15 dispatches)
    check.equal(len(rt2.device.log["passes"]), 3, label="benchmark passes (2 warmup + 1 timed)")
    check.equal(len(rt2.device.log["passes"][-1]), 15, label="timed benchmark dispatches (5 iters * 3 kernels)")
    check.that(
        rt2.device.log["readbacks"] >= 3,
        "benchmark must force GPU synchronization via read_buffer after the timed submit",
    )


@case("worked example on GPU: 3-layer residual MLP with single arena, 2 cached pipelines, and 1 compute pass", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    # Catches no_pipeline_cache, wrong_uniform_stride, always_realloc_arena, separate_compute_passes
    fg = ctx.solution
    _, x_np, ref, _, weights, plan = _worked_example_setup(fg)
    rt = fg.ArenaRuntime()
    c1 = rt.compile_plan(plan, weights)

    check.equal(rt.stats.arena_allocations, 1, label="1 static arena allocation")
    check.equal(rt.stats.pipelines_compiled, 2, label="2 cached pipelines for 3 kernels")
    check.equal(c1.weight_bytes, 8960, label="worked example weight_bytes")
    check.that(
        all(off % 256 == 0 for off in c1.weight_offsets.values()),
        f"every weight offset must be 256-byte aligned, got {c1.weight_offsets}",
    )
    check.equal(c1.arena_plan.total_bytes, 7680, label="worked example arena_bytes")
    check.equal(c1.arena_plan.naive_bytes, 9216, label="worked example naive_bytes")
    check.equal(rt.stats.arena_bytes, 7680, label="rt.stats.arena_bytes")
    check.equal(rt.stats.naive_bytes, 9216, label="rt.stats.naive_bytes")
    check.at_most("arena_allocations", rt.stats.arena_allocations, 1, unit="allocs")
    check.at_most("pipelines_compiled", rt.stats.pipelines_compiled, 2, unit="pipelines")

    with _instrument_wgpu_device(rt.device) as log:
        got = rt.run(c1, {"x": x_np})[0]

    check.equal(len(log["passes"]), 1, label="single compute pass per run")
    check.equal(len(log["passes"][0]), 3, label="3 dispatches inside compute pass")
    check.allclose(got, ref, rtol=1e-4, atol=1e-4, label="worked example 3-layer MLP GPU output")

    # Second compile reusing weights and arena: 0 new pipelines, 0 new arena allocations
    c2 = rt.compile_plan(
        plan,
        weights_buf=c1.weights_buf,
        weight_offsets=c1.weight_offsets,
        weight_bytes=c1.weight_bytes,
        arena_buf=c1.arena_buf,
    )
    check.equal(rt.stats.pipelines_compiled, 2, label="0 new pipelines on recompile")
    check.equal(rt.stats.arena_allocations, 1, label="0 new arena allocations on reuse")
    got2 = rt.run(c2, {"x": x_np})[0]
    check.allclose(got2, ref, rtol=1e-4, atol=1e-4, label="reused arena GPU output")


@case("GPU: arena buffer reuse and growth across small and large shapes", requires="webgpu")
def gpu_arena_reuse_and_growth(ctx):
    # Catches always_realloc_arena
    fg = ctx.solution
    rt = fg.ArenaRuntime()

    # Large graph first
    x_big = ctx.randn(4, 32, 32, scale=0.5)
    g_big = fg.Graph()
    g_big.add_input("x", x_big.shape)
    g_big.add_node("a", "silu", ("x",))
    g_big.add_node("b", "add", ("a", "x"))
    g_big.set_outputs(["b"])
    p_big = fg.build_fused_plan(g_big)
    c_big = rt.compile_plan(p_big)
    check.equal(rt.stats.arena_allocations, 1, label="initial arena allocation")

    # Smaller graph reuses the existing arena_buf -> 0 new allocations, 0 new pipelines (same WGSL!)
    x_small = ctx.randn(2, 8, 16, scale=0.5)
    g_small = fg.Graph()
    g_small.add_input("x", x_small.shape)
    g_small.add_node("a", "silu", ("x",))
    g_small.add_node("b", "add", ("a", "x"))
    g_small.set_outputs(["b"])
    p_small = fg.build_fused_plan(g_small)
    c_small = rt.compile_plan(
        p_small,
        weights_buf=c_big.weights_buf,
        weight_offsets=c_big.weight_offsets,
        weight_bytes=c_big.weight_bytes,
        arena_buf=c_big.arena_buf,
    )
    check.equal(rt.stats.arena_allocations, 1, label="small graph reuses big arena_buf")
    check.equal(rt.stats.pipelines_compiled, 1, label="small graph hits pipeline cache")
    check.that(c_small.arena_buf is c_big.arena_buf, "arena_buf must be reused when large enough")

    got_small = rt.run(c_small, {"x": x_small})[0]
    exp_small = fg.eval_graph(g_small, {"x": x_small})[0]
    check.allclose(got_small, exp_small, rtol=1e-4, atol=1e-4, label="small graph output on reused arena")

    # Even larger graph triggers a second arena allocation
    x_huge = ctx.randn(8, 64, 64, scale=0.5)
    g_huge = fg.Graph()
    g_huge.add_input("x", x_huge.shape)
    g_huge.add_node("a", "silu", ("x",))
    g_huge.add_node("b", "add", ("a", "x"))
    g_huge.set_outputs(["b"])
    p_huge = fg.build_fused_plan(g_huge)
    c_huge = rt.compile_plan(
        p_huge,
        weights_buf=c_big.weights_buf,
        weight_offsets=c_big.weight_offsets,
        weight_bytes=c_big.weight_bytes,
        arena_buf=c_big.arena_buf,
    )
    check.equal(rt.stats.arena_allocations, 2, label="huge graph grows arena_buf")
    got_huge = rt.run(c_huge, {"x": x_huge})[0]
    exp_huge = fg.eval_graph(g_huge, {"x": x_huge})[0]
    check.allclose(got_huge, exp_huge, rtol=1e-4, atol=1e-4, label="huge graph output after arena growth")


@case("GPU: bool graph output readback preserves bool dtype and exact values", requires="webgpu")
def gpu_bool_output_readback(ctx):
    # Catches wrong_bool_readback
    fg = ctx.solution
    a = ctx.randn(3, 7, scale=1.0)
    b = ctx.randn(3, 7, scale=1.0)
    g = fg.Graph()
    g.add_input("a", a.shape)
    g.add_input("b", b.shape)
    g.add_node("gt", "gt", ("a", "b"))
    g.add_node("s", "add", ("a", "b"))
    g.set_outputs(["gt", "s"])
    plan = fg.build_fused_plan(g)

    rt = fg.ArenaRuntime()
    compiled = rt.compile_plan(plan)
    got_gt, got_s = rt.run(compiled, {"a": a, "b": b})
    exp_gt, exp_s = fg.eval_graph(g, {"a": a, "b": b})

    check.that(got_gt.dtype == np.bool_, f"bool output dtype must be bool, got {got_gt.dtype}")
    check.equal(got_gt, exp_gt, label="bool output values")
    check.allclose(got_s, exp_s, rtol=1e-4, atol=1e-4, label="float32 sibling output")


@case("GPU: benchmark executes warmup + iters in one pass and returns accurate output and latency", requires="webgpu")
def gpu_benchmark_latency(ctx):
    # Catches benchmark_ignores_iters
    fg = ctx.solution
    _, x_np, ref, _, weights, plan = _worked_example_setup(fg)
    rt = fg.ArenaRuntime()
    compiled = rt.compile_plan(plan, weights)

    with _instrument_wgpu_device(rt.device) as log:
        outs, mean_ms = rt.benchmark(compiled, {"x": x_np}, warmup=2, iters=6)

    check.equal(len(outs), 1, label="benchmark output count")
    check.allclose(outs[0], ref, rtol=1e-4, atol=1e-4, label="benchmark output values")
    check.that(mean_ms > 0.0 and np.isfinite(mean_ms), f"benchmark mean_ms must be finite and positive, got {mean_ms}")
    # 2 warmup runs (1 pass each) + 1 timed compute pass containing 6 * 3 = 18 dispatches
    check.equal(len(log["passes"]), 3, label="benchmark passes (2 warmup + 1 timed)")
    check.equal(len(log["passes"][-1]), 18, label="timed benchmark dispatches (6 iters * 3 kernels)")
    ctx.metric("mean_ms", mean_ms, "ms")
