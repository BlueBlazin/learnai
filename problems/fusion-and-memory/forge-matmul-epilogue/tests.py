"""Tests for forge-matmul-epilogue, a lesson of the chain `forge`."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


def _peak_activation_bytes(fg, plan) -> int:
    """Compute exact peak live runtime activation bytes across plan.kernels."""
    g = plan.graph
    out_roots = {fg._resolve_operand_view(g, o)[0] for o in plan.outputs}
    rem: dict[str, int] = {}
    for k in plan.kernels:
        for inp in k.inputs:
            if inp in k.weight_inputs:
                continue
            rem[inp] = rem.get(inp, 0) + 1

    live: dict[str, int] = {}
    for n in g.inputs:
        if not g.nodes[n].attrs.get("is_weight", False) and (n in rem or n in out_roots):
            live[n] = g.nodes[n].type.nbytes
    peak = sum(live.values())
    for k in plan.kernels:
        for o in k.outputs:
            live[o] = g.nodes[o].type.nbytes
        peak = max(peak, sum(live.values()))
        for inp in k.inputs:
            if inp in rem:
                rem[inp] -= 1
                if rem[inp] == 0 and inp not in out_roots:
                    live.pop(inp, None)
    return peak


def _verify_plan_valid(fg, plan):
    g = plan.graph
    compute_nodes = {
        n
        for n, nd in g.nodes.items()
        if nd.op not in ("input", "const") and nd.op not in fg.VIEW_OPS
    }
    seen: set[str] = set()
    produced: set[str] = {n for n, nd in g.nodes.items() if nd.op in ("input", "const")}
    clusters: list[set[str]] = []
    for k in plan.kernels:
        kset = set(k.nodes)
        check.that(len(kset) == len(k.nodes) and len(kset) > 0, f"invalid kernel {k.name!r}")
        check.that(not (seen & kset), f"node duplicated across kernels in {k.name!r}")
        mm_ops = [n for n in k.nodes if g.nodes[n].op == "matmul"]
        check.that(len(mm_ops) <= 1, f"kernel {k.name!r} fused {len(mm_ops)} matmuls; at most 1 allowed")
        if mm_ops:
            check.equal(k.kind, "matmul", label=f"kernel {k.name!r} with matmul has kind 'matmul'")
        for inp in k.inputs:
            check.that(
                inp in produced,
                f"kernel {k.name!r} reads {inp!r} before any earlier kernel produces it",
            )
        seen.update(kset)
        produced.update(k.outputs)
        clusters.append(kset)
    check.equal(seen, compute_nodes, label="all compute nodes covered")
    check.that(fg.check_partition_acyclic(g, clusters), "plan partition must be acyclic")


@case("worked example: bias + silu + residual fuse onto matmul while matmul -> matmul stays separate", public=True)
def worked_example(ctx):
    # Catches no_epilogue_fusion and fuses_matmul_to_matmul
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4))
    g.add_input("w1", (4, 4), is_weight=True)
    g.add_input("b1", (4,), is_weight=True)
    g.add_input("w2", (4, 4), is_weight=True)
    g.add_node("m1", "matmul", ("x", "w1"))
    g.add_node("a1", "add", ("m1", "b1"))
    g.add_node("s1", "silu", ("a1",))
    g.add_node("r1", "add", ("s1", "x"))
    g.add_node("m2", "matmul", ("r1", "w2"))
    g.set_outputs(["m2"])

    orig_nodes = set(g.nodes.keys())
    plan = fg.build_fused_plan(g)
    check.equal(set(g.nodes.keys()), orig_nodes, label="input graph not mutated")
    _verify_plan_valid(fg, plan)

    check.at_most("kernels", len(plan.kernels), 2, unit="kernels")
    check.equal(len(plan.kernels), 2, label="two matmul kernels (m1+epilogue, then m2)")
    check.equal(plan.kernels[0].kind, "matmul", label="kernel 0 kind")
    check.equal(plan.kernels[1].kind, "matmul", label="kernel 1 kind")
    check.equal(set(plan.kernels[0].nodes), {"m1", "a1", "s1", "r1"}, label="epilogue fused onto m1")
    check.equal(set(plan.kernels[1].nodes), {"m2"}, label="m2 stays separate")

    ins = {
        "x": np.array([[1.0, 0.0, -1.0, 2.0], [0.5, 1.0, 0.0, -0.5]], dtype=np.float32),
        "w1": np.eye(4, dtype=np.float32),
        "b1": np.array([0.5, -0.5, 1.0, 0.0], dtype=np.float32),
        "w2": np.eye(4, dtype=np.float32) * 2.0,
    }
    got = fg.eval_plan(plan, ins)[0]
    exp = fg.eval_graph(g, ins)[0]
    check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="worked example eval_plan")
    check.allclose(
        got[0],
        np.array([4.452724, -0.377541, -2.0, 7.523188], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="worked example row 0",
    )


@case("_can_fuse_matmul_epilogue rejects shape mismatches, non-consumers, and non-elementwise ops", public=True)
def helper_checks_and_shape_guard(ctx):
    # Catches fuses_mismatched_epilogue_shape
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (1, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_input("big", (3, 4))
    g.add_node("mm", "matmul", ("x", "w"))          # (1, 4)
    g.add_node("ok_ep", "relu", ("mm",))            # (1, 4)
    g.add_node("broad_ep", "add", ("mm", "big"))    # (3, 4) mismatch!
    g.add_node("unrel", "relu", ("big",))           # (3, 4) does not consume mm
    g.add_node("red", "sum", ("mm",), {"dim": -1, "keepdim": True})
    g.set_outputs(["ok_ep", "broad_ep", "unrel", "red"])
    fg.infer_types(g)

    check.equal(fg._can_fuse_matmul_epilogue(g, {"mm"}, {"ok_ep"}), True, label="same-shape elementwise consumer")
    check.equal(fg._can_fuse_matmul_epilogue(g, {"mm"}, {"broad_ep"}), False, label="broadcast shape mismatch rejected")
    check.equal(fg._can_fuse_matmul_epilogue(g, {"mm"}, {"unrel"}), False, label="non-consumer rejected")
    check.equal(fg._can_fuse_matmul_epilogue(g, {"mm"}, {"red"}), False, label="reduction consumer rejected")
    check.equal(fg._can_fuse_matmul_epilogue(g, {"ok_ep"}, {"broad_ep"}), False, label="non-matmul cluster rejected")

    # End-to-end fuse_matmul_epilogues must keep broad_ep separate from mm
    g2 = fg.Graph()
    g2.add_input("x", (1, 4))
    g2.add_input("w", (4, 4), is_weight=True)
    g2.add_input("big", (3, 4))
    g2.add_node("mm", "matmul", ("x", "w"))
    g2.add_node("broad", "add", ("mm", "big"))
    g2.set_outputs(["broad"])
    plan2 = fg.fuse_matmul_epilogues(g2)
    _verify_plan_valid(fg, plan2)
    check.equal(len(plan2.kernels), 2, label="broadcast epilogue must stay separate from matmul")


@case("cycle legality prevents fusing residual add onto earlier matmul across second matmul", public=True)
def matmul_barrier_prevents_cyclic_epilogue(ctx):
    # Catches skips_cycle_check_in_matmul
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_input("w1", (4, 4), is_weight=True)
    g.add_input("w2", (4, 4), is_weight=True)
    g.add_node("m1", "matmul", ("x", "w1"))
    g.add_node("m2", "matmul", ("m1", "w2"))
    g.add_node("e", "add", ("m1", "m2"))
    g.set_outputs(["e"])

    plan = fg.fuse_matmul_epilogues(g)
    _verify_plan_valid(fg, plan)
    check.at_most("kernels", len(plan.kernels), 2, unit="kernels")
    check.equal(len(plan.kernels), 2, label="m1 stays separate; e fuses onto m2 without cycle")
    cluster_of = {n: idx for idx, k in enumerate(plan.kernels) for n in k.nodes}
    check.that(cluster_of["e"] != cluster_of["m1"], "e must not fuse onto m1 across barrier m2")
    check.equal(cluster_of["e"], cluster_of["m2"], label="e fuses legally onto m2")

    rng = np.random.default_rng(7)
    ins = {
        "x": rng.standard_normal((4, 4)).astype(np.float32),
        "w1": rng.standard_normal((4, 4)).astype(np.float32),
        "w2": rng.standard_normal((4, 4)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="barrier matmul eval_plan",
    )


@case("schedule_kernels minimizes peak live activation bytes on two-branch matmul DAG", public=True)
def schedule_kernels_reduces_peak_live_bytes(ctx):
    # Catches noop_schedule_kernels
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (8, 8))
    g.add_input("wb1", (8, 64), is_weight=True)
    g.add_input("wb2", (64, 8), is_weight=True)
    g.add_input("wm1", (8, 32), is_weight=True)
    g.add_input("wm2", (32, 8), is_weight=True)
    g.add_node("big", "matmul", ("x", "wb1"))         # 2048 B
    g.add_node("small_a", "matmul", ("big", "wb2"))   # 256 B
    g.add_node("med", "matmul", ("x", "wm1"))         # 1024 B
    g.add_node("small_b", "matmul", ("med", "wm2"))   # 256 B
    g.add_node("out", "add", ("small_a", "small_b"))  # 256 B
    g.set_outputs(["out"])

    # Build an explicit unscheduled plan in worst topological order [big, med, small_b, small_a, out]
    # (independent of how fuse_matmul_epilogues merges `out`)
    g_folded = fg.fold_views(g)
    raw_plan = fg._plan_from_clusters(
        g_folded,
        [{"big"}, {"med"}, {"small_a"}, {"small_b"}, {"out"}],
        ["matmul", "matmul", "matmul", "matmul", "elementwise"],
    )
    k_by_node = {k.nodes[0]: k for k in raw_plan.kernels}
    bad_kernels = [
        k_by_node["big"],
        k_by_node["med"],
        k_by_node["small_b"],
        k_by_node["small_a"],
        k_by_node["out"],
    ]
    bad_plan = fg.KernelPlan(raw_plan.graph, bad_kernels, list(raw_plan.outputs))
    check.equal(_peak_activation_bytes(fg, bad_plan), 3328, label="unscheduled baseline peak bytes")

    sched = fg.schedule_kernels(bad_plan)
    check.equal(
        [k.name for k in bad_plan.kernels],
        [k.name for k in bad_kernels],
        label="schedule_kernels must not mutate input plan",
    )
    _verify_plan_valid(fg, sched)
    peak = _peak_activation_bytes(fg, sched)
    check.at_most("peak_live_bytes", peak, 2560, unit="bytes")

    rng = np.random.default_rng(11)
    ins = {
        "x": rng.standard_normal((8, 8)).astype(np.float32),
        "wb1": rng.standard_normal((8, 64)).astype(np.float32),
        "wb2": rng.standard_normal((64, 8)).astype(np.float32),
        "wm1": rng.standard_normal((8, 32)).astype(np.float32),
        "wm2": rng.standard_normal((32, 8)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(sched, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="scheduled two-branch eval_plan",
    )


@case("independent same-shape contiguous copies fuse into 1 copy kernel")
def independent_same_shape_contiguous_copies_fuse(ctx):
    # Catches no_contiguous_fusion
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4))
    g.add_input("y", (2, 3, 4))
    g.add_node("px", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("rx", "reshape", ("px",), {"shape": (2, 12)})
    g.add_node("py", "permute", ("y",), {"dims": (0, 2, 1)})
    g.add_node("ry", "reshape", ("py",), {"shape": (2, 12)})
    g.set_outputs(["rx", "ry"])

    plan = fg.fuse_matmul_epilogues(g)
    _verify_plan_valid(fg, plan)
    check.at_most("kernels", len(plan.kernels), 1, unit="kernels")
    check.equal(plan.kernels[0].kind, "contiguous", label="fused contiguous copy kernel")

    rng = np.random.default_rng(19)
    ins = {
        "x": rng.standard_normal((2, 3, 4)).astype(np.float32),
        "y": rng.standard_normal((2, 3, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="fused contiguous copies eval")


@case("contiguous copies with mismatched shapes or a separating barrier stay separate")
def contiguous_fusion_respects_shape_and_acyclic_barrier(ctx):
    fg = ctx.solution
    # (a) Two independent contiguous copies of different shapes must stay 2 kernels
    g_diff = fg.Graph()
    g_diff.add_input("x", (2, 3, 4))
    g_diff.add_input("y", (2, 3, 5))
    g_diff.add_node("px", "permute", ("x",), {"dims": (0, 2, 1)})
    g_diff.add_node("rx", "reshape", ("px",), {"shape": (2, 12)})
    g_diff.add_node("py", "permute", ("y",), {"dims": (0, 2, 1)})
    g_diff.add_node("ry", "reshape", ("py",), {"shape": (2, 15)})
    g_diff.set_outputs(["rx", "ry"])

    plan_diff = fg.fuse_matmul_epilogues(g_diff)
    _verify_plan_valid(fg, plan_diff)
    check.equal(len(plan_diff.kernels), 2, label="different-shape contiguous copies must stay separate")

    # (b) Two same-shape contiguous copies separated by a matmul barrier must stay separate
    g_bar = fg.Graph()
    g_bar.add_input("x", (2, 3, 4))
    g_bar.add_input("w", (6, 6), is_weight=True)
    g_bar.add_node("p1", "permute", ("x",), {"dims": (0, 2, 1)})
    g_bar.add_node("r1", "reshape", ("p1",), {"shape": (4, 6)})
    g_bar.add_node("m", "matmul", ("r1", "w"))
    g_bar.add_node("rm", "reshape", ("m",), {"shape": (2, 3, 4)})
    g_bar.add_node("p2", "permute", ("rm",), {"dims": (0, 2, 1)})
    g_bar.add_node("r2", "reshape", ("p2",), {"shape": (4, 6)})
    g_bar.set_outputs(["r2"])

    plan_bar = fg.fuse_matmul_epilogues(g_bar)
    _verify_plan_valid(fg, plan_bar)
    contig_kernels = [k for k in plan_bar.kernels if k.kind == "contiguous"]
    check.equal(len(contig_kernels), 2, label="barrier-separated same-shape contiguous copies stay separate")

    rng = np.random.default_rng(23)
    ins_bar = {
        "x": rng.standard_normal((2, 3, 4)).astype(np.float32),
        "w": rng.standard_normal((6, 6)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan_bar, ins_bar)[0],
        fg.eval_graph(g_bar, ins_bar)[0],
        rtol=1e-4,
        atol=1e-5,
        label="barrier-separated contiguous copies eval",
    )


@case("schedule_kernels accounts for freed bytes when freeing kernel has larger alloc_b")
def schedule_kernels_accounts_for_freed_bytes(ctx):
    fg = ctx.solution
    # x (2048 B) is consumed only by k1 (output 1280 B -> delta = -768 B).
    # y (256 B, also graph output so never freed) is consumed by k2 (output 1024 B -> delta = +1024 B).
    # Naive alloc_b-only ordering picks k2 (1024 < 1280) first, giving peak 4608 B instead of 3584 B.
    g = fg.Graph()
    g.add_input("x", (8, 64))
    g.add_input("y", (8, 8))
    g.add_input("w1", (64, 40), is_weight=True)
    g.add_input("w2", (8, 32), is_weight=True)
    g.add_node("k1", "matmul", ("x", "w1"))  # 1280 B, frees x (2048 B)
    g.add_node("k2", "matmul", ("y", "w2"))  # 1024 B, frees 0 B
    g.set_outputs(["k1", "k2", "y"])

    g_folded = fg.fold_views(g)
    raw = fg._plan_from_clusters(g_folded, [{"k2"}, {"k1"}], ["matmul", "matmul"])
    k_by_node = {k.nodes[0]: k for k in raw.kernels}
    bad_plan = fg.KernelPlan(raw.graph, [k_by_node["k2"], k_by_node["k1"]], list(raw.outputs))
    check.equal(_peak_activation_bytes(fg, bad_plan), 4608, label="unscheduled [k2, k1] peak bytes")

    sched = fg.schedule_kernels(bad_plan)
    _verify_plan_valid(fg, sched)
    check.at_most("peak_live_bytes", _peak_activation_bytes(fg, sched), 3584, unit="bytes")

    rng = np.random.default_rng(31)
    ins = {
        "x": rng.standard_normal((8, 64)).astype(np.float32),
        "y": rng.standard_normal((8, 8)).astype(np.float32),
        "w1": rng.standard_normal((64, 40)).astype(np.float32),
        "w2": rng.standard_normal((8, 32)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(sched, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="freed-bytes schedule eval")


@case("SwiGLU MLP block fuses activations onto projections into 3 matmul kernels")
def swiglu_mlp_full_pipeline(ctx):
    fg = ctx.solution

    class SwiGLU(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_gate = nn.Linear(8, 16)
            self.w_up = nn.Linear(8, 16)
            self.w_down = nn.Linear(16, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    torch.manual_seed(3)
    x = torch.randn(4, 8)
    mod = SwiGLU()
    g, weights = fg.from_fx(mod, x)
    plan = fg.build_fused_plan(g)
    _verify_plan_valid(fg, plan)
    check.at_most("kernels", len(plan.kernels), 3, unit="kernels")
    check.equal(len(plan.kernels), 3, label="SwiGLU MLP fuses into 3 matmul kernels")
    check.that(all(k.kind == "matmul" for k in plan.kernels), "all 3 SwiGLU kernels are matmul")

    got = fg.eval_plan(plan, {"x": x.numpy(), **weights})[0]
    exp = mod(x).detach().numpy()
    check.allclose(got, exp, rtol=1e-4, atol=1e-4, label="SwiGLU eval_plan")


@case("RMSNorm + Linear + residual block fuses reduction and matmul epilogue end-to-end")
def rmsnorm_plus_linear_residual(ctx):
    fg = ctx.solution

    class NormLinearRes(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_norm = nn.Parameter(torch.ones(8))
            self.proj = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.w_norm
            return F.silu(self.proj(h)) + x

    torch.manual_seed(5)
    x = torch.randn(3, 8)
    mod = NormLinearRes()
    g, weights = fg.from_fx(mod, x)
    plan = fg.build_fused_plan(g)
    _verify_plan_valid(fg, plan)
    check.at_most("kernels", len(plan.kernels), 2, unit="kernels")
    check.equal([k.kind for k in plan.kernels], ["reduction", "matmul"], label="1 reduction + 1 matmul kernel")

    got = fg.eval_plan(plan, {"x": x.numpy(), **weights})[0]
    exp = mod(x).detach().numpy()
    check.allclose(got, exp, rtol=1e-4, atol=1e-4, label="NormLinearRes eval_plan")


@case("schedule_kernels handles 0/1-kernel plans and never counts graph outputs or weights as freed")
def schedule_edge_cases_and_outputs(ctx):
    fg = ctx.solution
    # 0-kernel plan (pure contiguous view pass-through)
    g0 = fg.Graph()
    g0.add_input("x", (2, 4))
    g0.add_node("v", "reshape", ("x",), {"shape": (4, 2)})
    g0.set_outputs(["v"])
    p0 = fg.fuse_matmul_epilogues(g0)
    check.equal(len(p0.kernels), 0, label="pure view graph produces 0-kernel plan")
    s0 = fg.schedule_kernels(p0)
    check.equal(len(s0.kernels), 0, label="0-kernel schedule remains empty")
    x0 = np.arange(8, dtype=np.float32).reshape(2, 4)
    check.allclose(fg.eval_plan(s0, {"x": x0})[0], fg.eval_graph(g0, {"x": x0})[0], rtol=1e-4, atol=1e-5, label="0-kernel eval")

    # Single-kernel plan
    g1 = fg.Graph()
    g1.add_input("x", (2, 4))
    g1.add_node("a", "relu", ("x",))
    g1.set_outputs(["a"])
    p1 = fg.fuse_matmul_epilogues(g1)
    s1 = fg.schedule_kernels(p1)
    check.equal(len(s1.kernels), 1, label="single-kernel schedule")

    # Large graph output (x: 2048 B) must NOT be treated as freed by k1.
    # If x were wrongly counted as freed, k1 delta = 1280 - 2048 = -768 beats k2 delta = 1024 - 256 = +768.
    g_out = fg.Graph()
    g_out.add_input("x", (8, 64))
    g_out.add_input("y", (8, 8))
    g_out.add_input("w1", (64, 40), is_weight=True)
    g_out.add_input("w2", (8, 32), is_weight=True)
    g_out.add_node("k1", "matmul", ("x", "w1"))
    g_out.add_node("k2", "matmul", ("y", "w2"))
    g_out.set_outputs(["x", "k1", "k2"])
    raw_out = fg._plan_from_clusters(fg.fold_views(g_out), [{"k1"}, {"k2"}], ["matmul", "matmul"])
    ko = {k.nodes[0]: k for k in raw_out.kernels}
    sched_out = fg.schedule_kernels(fg.KernelPlan(raw_out.graph, [ko["k1"], ko["k2"]], list(raw_out.outputs)))
    _verify_plan_valid(fg, sched_out)
    check.at_most("graph_output_not_freed_peak", _peak_activation_bytes(fg, sched_out), 4352, unit="bytes")

    # Large weight (w_big: 16384 B) must NOT be treated as freed by k1.
    g_wt = fg.Graph()
    g_wt.add_input("x1", (8, 64))
    g_wt.add_input("x2", (8, 16))
    g_wt.add_input("w_big", (64, 64), is_weight=True)
    g_wt.add_input("w2", (16, 32), is_weight=True)
    g_wt.add_node("k1", "matmul", ("x1", "w_big"))
    g_wt.add_node("k2", "matmul", ("x2", "w2"))
    g_wt.set_outputs(["x1", "k1", "k2"])
    raw_wt = fg._plan_from_clusters(fg.fold_views(g_wt), [{"k1"}, {"k2"}], ["matmul", "matmul"])
    kw = {k.nodes[0]: k for k in raw_wt.kernels}
    sched_wt = fg.schedule_kernels(fg.KernelPlan(raw_wt.graph, [kw["k1"], kw["k2"]], list(raw_wt.outputs)))
    _verify_plan_valid(fg, sched_wt)
    check.at_most("weight_not_freed_peak", _peak_activation_bytes(fg, sched_wt), 5120, unit="bytes")

    # Graph where one branch output is also a graph output (cannot be freed)
    g2 = fg.Graph()
    g2.add_input("x", (4, 8))
    g2.add_input("w1", (8, 32), is_weight=True)
    g2.add_input("w2", (32, 8), is_weight=True)
    g2.add_input("w3", (8, 8), is_weight=True)
    g2.add_node("big", "matmul", ("x", "w1"))
    g2.add_node("shrink", "matmul", ("big", "w2"))
    g2.add_node("side", "matmul", ("x", "w3"))
    g2.add_node("out", "add", ("shrink", "side"))
    g2.set_outputs(["out", "side"])

    plan = fg.build_fused_plan(g2)
    _verify_plan_valid(fg, plan)
    rng = np.random.default_rng(29)
    ins = {
        "x": rng.standard_normal((4, 8)).astype(np.float32),
        "w1": rng.standard_normal((8, 32)).astype(np.float32),
        "w2": rng.standard_normal((32, 8)).astype(np.float32),
        "w3": rng.standard_normal((8, 8)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g2, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="multi-output scheduled eval")
