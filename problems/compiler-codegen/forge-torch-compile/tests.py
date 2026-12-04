"""Tests for forge-torch-compile, a lesson of the chain `forge`."""

import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


class _SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = nn.Linear(32, 64)
        self.w2 = nn.Linear(32, 64)
        self.w3 = nn.Linear(64, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class _FakeBuffer:
    def __init__(self, size: int, usage: int) -> None:
        self.size = int(size)
        self.usage = int(usage)
        self.data = bytearray(self.size)


class _FakeComputePass:
    def set_pipeline(self, pipeline) -> None:
        pass

    def set_bind_group(self, index: int, bind_group, *args, **kwargs) -> None:
        pass

    def dispatch_workgroups(self, gx: int, gy: int = 1, gz: int = 1) -> None:
        pass

    def end(self) -> None:
        pass


class _FakeEncoder:
    def begin_compute_pass(self, **kwargs) -> _FakeComputePass:
        return _FakeComputePass()

    def finish(self):
        return ("cmdbuf",)


class _FakeQueue:
    def write_buffer(self, buf: _FakeBuffer, offset: int, data, *args, **kwargs) -> None:
        raw = memoryview(data).tobytes()
        buf.data[offset : offset + len(raw)] = raw

    def read_buffer(self, buf: _FakeBuffer, buffer_offset: int = 0, size: int | None = None) -> bytes:
        end = buf.size if size is None else buffer_offset + int(size)
        return bytes(buf.data[buffer_offset:end])

    def submit(self, command_buffers) -> None:
        pass


class _FakeGPUDevice:
    def __init__(self) -> None:
        self.queue = _FakeQueue()
        self._pipe_id = 0
        self.buffer_creates = 0
        self.bind_group_creates = 0

    def create_bind_group_layout(self, *, entries, label: str = ""):
        return ("bgl", list(entries))

    def create_pipeline_layout(self, *, bind_group_layouts, label: str = ""):
        return ("pl", list(bind_group_layouts))

    def create_shader_module(self, *, code: str, label: str = "", **kwargs):
        return ("shader", code)

    def create_compute_pipeline(self, *, layout, compute, label: str = ""):
        self._pipe_id += 1
        return ("pipeline", self._pipe_id)

    def create_buffer(self, *, size: int, usage: int, label: str = "", **kwargs) -> _FakeBuffer:
        self.buffer_creates += 1
        return _FakeBuffer(size, usage)

    def create_buffer_with_data(self, *, data, usage: int, label: str = "") -> _FakeBuffer:
        self.buffer_creates += 1
        raw = memoryview(data).tobytes()
        buf = _FakeBuffer(len(raw), usage)
        buf.data[:] = raw
        return buf

    def create_bind_group(self, *, layout, entries, label: str = ""):
        self.bind_group_creates += 1
        return ("bg", list(entries))

    def create_command_encoder(self, *, label: str = "") -> _FakeEncoder:
        return _FakeEncoder()


@case("CPU: optimize_graph runs CSE, DCE, algebraic simplification, view folding, and preserves input graph", public=True)
def cpu_optimize_graph(ctx):
    # Catches optimize_skips_passes
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4, 8))
    g.add_const("zero", 0.0)
    g.add_const("one", 1.0)
    # Duplicate subexpressions (CSE)
    g.add_node("s1", "silu", ("x",))
    g.add_node("s2", "silu", ("x",))
    # Dead branch (DCE)
    g.add_node("dead", "exp", ("x",))
    # Algebraic identities
    g.add_node("a1", "add", ("s1", "zero"))
    g.add_node("m1", "mul", ("s2", "one"))
    g.add_node("sum_s", "add", ("a1", "m1"))
    # Redundant permute pair (view folding)
    g.add_node("p1", "permute", ("sum_s",), {"dims": (0, 2, 1)})
    g.add_node("p2", "permute", ("p1",), {"dims": (0, 2, 1)})
    g.set_outputs(["p2"])

    orig_count = len(g.nodes)
    opt = fg.optimize_graph(g)
    check.equal(len(g.nodes), orig_count, label="optimize_graph must not mutate input graph")
    check.that("dead" not in opt.nodes, "optimize_graph must eliminate dead nodes (DCE)")
    check.equal(
        sum(1 for nd in opt.nodes.values() if nd.op == "silu"),
        1,
        label="optimize_graph must deduplicate identical silu nodes (CSE)",
    )
    check.that(
        len(opt.nodes) <= orig_count - 4,
        f"optimize_graph should collapse CSE, DCE, and identity ops (orig {orig_count}, got {len(opt.nodes)})",
    )
    check.at_most("optimized_nodes", len(opt.nodes), orig_count - 4, unit="nodes")

    x = ctx.randn(2, 4, 8, scale=0.5)
    check.allclose(
        fg.eval_graph(opt, {"x": x})[0],
        fg.eval_graph(g, {"x": x})[0],
        rtol=1e-5,
        atol=1e-5,
        label="optimize_graph numerical equivalence",
    )

    # assume_finite=True folds x * 0 -> 0 while assume_finite=False preserves it
    g_fin = fg.Graph()
    g_fin.add_input("x", (2, 4))
    g_fin.add_const("z", 0.0)
    g_fin.add_node("mz", "mul", ("x", "z"))
    g_fin.set_outputs(["mz"])
    opt_safe = fg.optimize_graph(g_fin, assume_finite=False)
    opt_fin = fg.optimize_graph(g_fin, assume_finite=True)
    check.that(
        "mz" in opt_safe.nodes and opt_safe.nodes["mz"].op == "mul",
        "optimize_graph(assume_finite=False) must keep x * 0",
    )
    check.that(
        opt_fin.nodes[opt_fin.outputs[0]].op == "const",
        "optimize_graph(assume_finite=True) must fold x * 0 to a constant",
    )

    # fold_views attaches 'view' and 'view_root' metadata to surviving permute nodes
    g_perm = fg.Graph()
    g_perm.add_input("x", (2, 3, 4))
    g_perm.add_node("p", "permute", ("x",), {"dims": (0, 2, 1)})
    g_perm.add_node("r", "relu", ("p",))
    g_perm.set_outputs(["r"])
    opt_perm = fg.optimize_graph(g_perm)
    check.that(
        "p" in opt_perm.nodes
        and "view" in opt_perm.nodes["p"].attrs
        and "view_root" in opt_perm.nodes["p"].attrs,
        "optimize_graph must run fold_views and attach 'view' and 'view_root' metadata on surviving permute",
    )


@case("CPU: guard cache hits, dynamic respecialization, B==1 guard failure, weights and arena reuse", public=True)
def cpu_guard_cache_and_reuse(ctx):
    # Catches no_guard_check, skips_guard_failure_check, reuploads_weights_on_dynamic,
    # stale_arena_buf_not_updated, always_returns_tuple on headless CI.
    fg = ctx.solution
    torch.manual_seed(8)
    mod = _SwiGLU().eval()
    dev = _FakeGPUDevice()
    rt = fg.ArenaRuntime(device=dev)
    compiled = fg.compile(mod, runtime=rt)
    check.that(isinstance(compiled, fg.CompiledModule), "compile() must return a CompiledModule")

    # 1. First call: (2, 8, 32)
    y1 = compiled(torch.randn(2, 8, 32))
    check.that(isinstance(y1, torch.Tensor), "single-output module must return a torch.Tensor, not a tuple")
    check.equal(tuple(y1.shape), (2, 8, 32), label="first output shape")
    check.equal(compiled.stats.compiles, 1, label="compiles after first call")
    check.equal(compiled.stats.cache_hits, 0, label="cache_hits after first call")
    check.equal(compiled.stats.guard_failures, 0, label="guard_failures after first call")
    pipes_1 = rt.stats.pipelines_compiled
    w_buf_1 = compiled.last_compiled.weights_buf
    prev_compiled = compiled.last_compiled
    prev_bufs = dev.buffer_creates
    prev_bgs = dev.bind_group_creates
    check.equal(rt.stats.arena_allocations, 1, label="arena_allocations after first call")

    # 1b. Exact-shape repeat call: must hit by_shape cache with 0 new buffers or bind groups
    y1_rep = compiled(torch.randn(2, 8, 32))
    check.equal(tuple(y1_rep.shape), (2, 8, 32), label="repeat output shape")
    check.that(
        compiled.last_compiled is prev_compiled,
        "exact-shape repeat call must reuse cached CompiledGraph from by_shape",
    )
    check.equal(dev.buffer_creates, prev_bufs, label="0 new GPU buffers on exact-shape repeat")
    check.equal(dev.bind_group_creates, prev_bgs, label="0 new bind groups on exact-shape repeat")
    check.equal(compiled.stats.compiles, 1, label="no recompile on exact-shape repeat")
    check.equal(compiled.stats.cache_hits, 1, label="cache_hit on exact-shape repeat")

    # 2. Larger dynamic shape (2, 32, 32): guard hit, 0 new shaders, weights reused, arena grows once
    y2 = compiled(torch.randn(2, 32, 32))
    check.equal(tuple(y2.shape), (2, 32, 32), label="dynamic output shape")
    check.equal(compiled.stats.compiles, 1, label="no recompile on guarded dynamic shape")
    check.equal(compiled.stats.cache_hits, 2, label="cache_hit on dynamic shape")
    check.equal(compiled.stats.guard_failures, 0, label="no guard failure on dynamic shape")
    check.equal(rt.stats.pipelines_compiled, pipes_1, label="0 new pipelines on dynamic shape")
    check.that(
        compiled.last_compiled.weights_buf is w_buf_1,
        "dynamic respecialization must reuse matched_entry.weights_buf",
    )
    check.equal(rt.stats.arena_allocations, 2, label="arena grew once for larger (2, 32, 32) shape")

    # 3. Intermediate dynamic shape (2, 16, 32): must reuse the grown arena_buf (still 2 allocs!)
    compiled(torch.randn(2, 16, 32))
    check.equal(compiled.stats.compiles, 1, label="still 1 compile on (2, 16, 32)")
    check.equal(compiled.stats.cache_hits, 3, label="third cache hit")
    check.equal(
        rt.stats.arena_allocations,
        2,
        label="matched_entry.arena_buf must update after growth so (2, 16, 32) allocates 0 new arenas",
    )

    # 4. B == 1 violates x_0 >= 2 -> guard failure + recompile
    y4 = compiled(torch.randn(1, 16, 32))
    check.equal(tuple(y4.shape), (1, 16, 32), label="B==1 output shape")
    check.equal(compiled.stats.guard_failures, 1, label="guard_failure on B==1")
    check.equal(compiled.stats.compiles, 2, label="second compile for B==1 specialization")

    # 5. compile(..., assume_finite=True) forwards assume_finite into optimize_graph
    class _ReluPlusZero(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(x) + x * 0.0

    c_safe = fg.compile(_ReluPlusZero().eval(), runtime=fg.ArenaRuntime(device=_FakeGPUDevice()), assume_finite=False)
    c_safe(torch.randn(2, 4))
    c_fin = fg.compile(_ReluPlusZero().eval(), runtime=fg.ArenaRuntime(device=_FakeGPUDevice()), assume_finite=True)
    c_fin(torch.randn(2, 4))
    safe_ops = [nd.op for nd in c_safe.last_compiled.plan.graph.nodes.values()]
    fin_ops = [nd.op for nd in c_fin.last_compiled.plan.graph.nodes.values()]
    check.that("mul" in safe_ops, "compile(assume_finite=False) must keep x * 0.0")
    check.that("mul" not in fin_ops, "compile(assume_finite=True) must fold x * 0.0 away")


@case("worked example on GPU: SwiGLU (2,16,32) -> (3,24,32) guard hit -> (1,16,32) guard failure", public=True, requires="webgpu")
def worked_example_swiglu_gpu(ctx):
    # Catches no_guard_check, skips_guard_failure_check, reuploads_weights_on_dynamic, always_returns_tuple
    fg = ctx.solution
    torch.manual_seed(8)
    mod = _SwiGLU().eval()
    compiled = fg.compile(mod)

    x1 = torch.randn(2, 16, 32)
    x2 = torch.randn(3, 24, 32)
    x3 = torch.randn(1, 16, 32)

    y1 = compiled(x1)
    check.that(isinstance(y1, torch.Tensor), "single-output CompiledModule must return torch.Tensor")
    check.equal(compiled.stats.compiles, 1, label="compiles after (2, 16, 32)")
    check.equal(compiled.stats.cache_hits, 0, label="cache_hits after (2, 16, 32)")
    check.equal(compiled.stats.guard_failures, 0, label="guard_failures after (2, 16, 32)")
    pipes_after_first = compiled.runtime.stats.pipelines_compiled
    w_buf_first = compiled.last_compiled.weights_buf
    with torch.no_grad():
        ref1 = mod(x1).numpy()
    check.allclose(y1.numpy(), ref1, rtol=1e-4, atol=1e-4, label="worked example call 1 (2, 16, 32)")

    # Call 2: dynamic B and T both >= 2 -> guard hit, 0 new shader pipelines, weights reused
    y2 = compiled(x2)
    check.equal(compiled.stats.compiles, 1, label="0 recompiles on (3, 24, 32)")
    check.equal(compiled.stats.cache_hits, 1, label="1 cache hit on (3, 24, 32)")
    check.equal(compiled.stats.guard_failures, 0, label="0 guard failures on (3, 24, 32)")
    check.equal(
        compiled.runtime.stats.pipelines_compiled,
        pipes_after_first,
        label="0 new WGSL pipelines on dynamic shape",
    )
    check.that(
        compiled.last_compiled.weights_buf is w_buf_first,
        "dynamic shape hit must reuse compiled weights_buf",
    )
    check.at_most("compiles_after_dynamic", compiled.stats.compiles, 1, unit="compiles")
    check.at_most(
        "new_pipelines_on_dynamic",
        compiled.runtime.stats.pipelines_compiled - pipes_after_first,
        0,
        unit="pipelines",
    )
    with torch.no_grad():
        ref2 = mod(x2).numpy()
    check.allclose(y2.numpy(), ref2, rtol=1e-4, atol=1e-4, label="worked example call 2 (3, 24, 32)")

    # Call 3: B == 1 -> guard x_0 >= 2 fails -> recompiles specialized B == 1
    y3 = compiled(x3)
    check.equal(compiled.stats.guard_failures, 1, label="1 guard failure on B==1")
    check.equal(compiled.stats.compiles, 2, label="2 compiles after B==1")
    with torch.no_grad():
        ref3 = mod(x3).numpy()
    check.allclose(y3.numpy(), ref3, rtol=1e-4, atol=1e-4, label="worked example call 3 (1, 16, 32)")


@case("GPU: multi-input and multi-output module returns tuple and caches dynamic shapes", requires="webgpu")
def gpu_multi_input_multi_output(ctx):
    # Catches always_returns_tuple (inverse check: multi-output must stay tuple) and input zipping bugs
    fg = ctx.solution

    class PairMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = F.silu(self.proj(a))
            return h + b, h * b

    torch.manual_seed(14)
    mod = PairMod().eval()
    compiled = fg.compile(mod)

    a1, b1 = torch.randn(2, 10, 16), torch.randn(2, 10, 16)
    out1 = compiled(a1, b1)
    check.that(isinstance(out1, tuple) and len(out1) == 2, "multi-output module must return a 2-tuple")
    with torch.no_grad():
        r1a, r1b = mod(a1, b1)
    check.allclose(out1[0].numpy(), r1a.numpy(), rtol=1e-4, atol=1e-4, label="multi-output[0] first shape")
    check.allclose(out1[1].numpy(), r1b.numpy(), rtol=1e-4, atol=1e-4, label="multi-output[1] first shape")

    pipes_1 = compiled.runtime.stats.pipelines_compiled
    a2, b2 = torch.randn(3, 14, 16), torch.randn(3, 14, 16)
    out2 = compiled(a2, b2)
    check.equal(compiled.stats.compiles, 1, label="multi-input dynamic shape hits guard cache")
    check.equal(compiled.stats.cache_hits, 1, label="multi-input cache_hits == 1")
    check.equal(compiled.runtime.stats.pipelines_compiled, pipes_1, label="0 new shaders on multi-input dynamic shape")
    with torch.no_grad():
        r2a, r2b = mod(a2, b2)
    check.allclose(out2[0].numpy(), r2a.numpy(), rtol=1e-4, atol=1e-4, label="multi-output[0] dynamic shape")
    check.allclose(out2[1].numpy(), r2b.numpy(), rtol=1e-4, atol=1e-4, label="multi-output[1] dynamic shape")


@case("GPU: arena growth on larger dynamic shape is retained for subsequent calls", requires="webgpu")
def gpu_arena_growth_retained(ctx):
    # Catches stale_arena_buf_not_updated
    fg = ctx.solution
    torch.manual_seed(21)
    mod = _SwiGLU().eval()
    compiled = fg.compile(mod)

    x_small = torch.randn(2, 8, 32)
    x_big = torch.randn(2, 48, 32)
    x_mid = torch.randn(2, 24, 32)

    y_small = compiled(x_small)
    check.equal(compiled.runtime.stats.arena_allocations, 1, label="1 arena after (2, 8, 32)")
    y_big = compiled(x_big)
    check.equal(compiled.runtime.stats.arena_allocations, 2, label="2 arenas after growth to (2, 48, 32)")
    y_mid = compiled(x_mid)
    check.equal(
        compiled.runtime.stats.arena_allocations,
        2,
        label="0 extra arena allocations when (2, 24, 32) reuses grown arena",
    )
    check.at_most("arena_allocations", compiled.runtime.stats.arena_allocations, 2, unit="allocs")

    with torch.no_grad():
        for lbl, y, x in [("small", y_small, x_small), ("big", y_big, x_big), ("mid", y_mid, x_mid)]:
            check.that(isinstance(y, torch.Tensor), f"arena growth {lbl}: expected torch.Tensor, got {type(y).__name__}")
            check.allclose(y.numpy(), mod(x).numpy(), rtol=1e-4, atol=1e-4, label=f"arena growth {lbl}")
