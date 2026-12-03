"""Tests for forge-reduction-fusion, a lesson of the chain `forge`."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from learnai.judge import case, check


def _verify_reduction_plan(fg, plan):
    g = plan.graph
    compute_nodes = {
        n
        for n, nd in g.nodes.items()
        if nd.op not in ("input", "const") and nd.op not in fg.VIEW_OPS
    }
    seen: set[str] = set()
    clusters: list[set[str]] = []
    for k in plan.kernels:
        kset = set(k.nodes)
        check.that(len(kset) == len(k.nodes) and len(kset) > 0, f"invalid node list in kernel {k.name!r}")
        check.that(not (seen & kset), f"duplicate node assignment across kernels in {k.name!r}")
        red_ops = [n for n in k.nodes if g.nodes[n].op in fg.REDUCE_OPS]
        check.that(
            len(red_ops) <= 1,
            f"kernel {k.name!r} contains {len(red_ops)} reduction ops ({red_ops}); at most 1 is allowed",
        )
        if red_ops:
            check.equal(k.kind, "reduction", label=f"kernel {k.name!r} with reduction op has kind 'reduction'")
        seen.update(kset)
        clusters.append(kset)
    check.equal(seen, compute_nodes, label="all compute nodes covered")
    check.that(fg.check_partition_acyclic(g, clusters), "fused reduction partition must be acyclic")


@case("worked example: RMSNorm fuses to 1 kernel and Softmax fuses to 2 kernels", public=True)
def worked_example_rmsnorm_and_softmax(ctx):
    # Catches skips_prologue_fusion, skips_scalar_epilogue_fusion, skips_row_epilogue_fusion, merges_two_reductions
    fg = ctx.solution

    class NormMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.w

    class SoftmaxMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.softmax(x, dim=-1)

    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)

    g_norm, w_norm = fg.from_fx(NormMod(), x)
    orig_norm_nodes = set(g_norm.nodes.keys())
    plan_norm = fg.fuse_reductions(g_norm)
    check.equal(set(g_norm.nodes.keys()), orig_norm_nodes, label="input graph not mutated")
    _verify_reduction_plan(fg, plan_norm)
    check.at_most("rmsnorm_kernels", len(plan_norm.kernels), 1, unit="kernels")
    check.equal(plan_norm.kernels[0].output_shape, (2, 4), label="RMSNorm output_shape")

    got_norm = fg.eval_plan(plan_norm, {"x": x.numpy(), **w_norm})[0]
    exp_norm = fg.eval_graph(g_norm, {"x": x.numpy(), **w_norm})[0]
    check.allclose(got_norm, exp_norm, rtol=1e-4, atol=1e-5, label="RMSNorm eval_plan")
    check.allclose(
        got_norm[0],
        np.array([0.365148, 0.730296, 1.095444, 1.460592], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="RMSNorm row 0",
    )

    g_sm, _ = fg.from_fx(SoftmaxMod(), x)
    plan_sm = fg.fuse_reductions(g_sm)
    _verify_reduction_plan(fg, plan_sm)
    check.at_most("softmax_kernels", len(plan_sm.kernels), 2, unit="kernels")
    check.equal(len(plan_sm.kernels), 2, label="Softmax requires 2 reduction kernels (amax then sum)")

    got_sm = fg.eval_plan(plan_sm, {"x": x.numpy()})[0]
    check.allclose(got_sm, F.softmax(x, dim=-1).numpy(), rtol=1e-4, atol=1e-5, label="Softmax eval_plan")
    check.allclose(
        got_sm[0],
        np.array([0.032059, 0.087144, 0.236883, 0.643914], dtype=np.float32),
        rtol=1e-4,
        atol=1e-5,
        label="Softmax row 0",
    )


@case("_reduction_outer_shape and _can_fuse_into_reduction role and axis checks", public=True)
def helper_role_and_axis_checks(ctx):
    # Catches allows_non_last_axis_row_epilogue and merges_two_reductions
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_node("sq", "mul", ("x", "x"))
    g.add_node("r_last", "sum", ("sq",), {"dim": -1, "keepdim": True})
    g.add_node("sc_last", "rsqrt", ("r_last",))
    g.add_node("row_last", "mul", ("x", "sc_last"))
    g.add_node("r_axis0", "sum", ("sq",), {"dim": 0, "keepdim": True})
    g.add_node("sc_axis0", "rsqrt", ("r_axis0",))
    g.add_node("row_axis0", "mul", ("x", "sc_axis0"))
    g.add_node("r_multi", "sum", ("sq",), {"dim": (0, 1), "keepdim": True})
    g.add_node("r_max", "amax", ("sq",), {"dim": -1, "keepdim": True})
    g.set_outputs(["row_last", "row_axis0", "r_multi", "r_max"])
    fg.infer_types(g)

    check.equal(fg._reduction_outer_shape(g, "r_last"), (3, 1), label="_reduction_outer_shape dim=-1")
    check.equal(fg._reduction_outer_shape(g, "r_axis0"), (1, 4), label="_reduction_outer_shape dim=0")

    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sq"}, "prologue"), True, label="valid prologue")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sc_last"}, "prologue"), False, label="wrong prologue shape")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sc_last"}, "scalar_epilogue"), True, label="valid scalar_epilogue")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"row_last"}, "scalar_epilogue"), False, label="wrong scalar_epilogue shape")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"row_last"}, "row_epilogue"), True, label="last-axis row_epilogue allowed")
    check.equal(fg._can_fuse_into_reduction(g, {"r_axis0"}, {"row_axis0"}, "row_epilogue"), False, label="non-last-axis dim=0 row_epilogue rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_multi"}, {"row_last"}, "row_epilogue"), False, label="multi-axis row_epilogue rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"r_max"}, "scalar_epilogue"), False, label="cannot fuse second reduction")
    check.equal(fg._can_fuse_into_reduction(g, {"sq"}, {"sc_last"}, "scalar_epilogue"), False, label="0-reduction red_cluster rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last", "r_max"}, {"sc_last"}, "scalar_epilogue"), False, label="2-reduction red_cluster rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sq", "sc_last"}, "prologue"), False, label="mixed-shape cand_cluster prologue rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sq", "sc_last"}, "scalar_epilogue"), False, label="mixed-shape cand_cluster scalar_epilogue rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sq", "sc_last"}, "row_epilogue"), False, label="mixed-shape cand_cluster row_epilogue rejected")
    check.equal(fg._can_fuse_into_reduction(g, {"r_last"}, {"sq"}, "unknown_role"), False, label="unknown role rejected")


@case("non-last-axis reduction fuses prologue and scalar epilogue but keeps row epilogue separate", public=True)
def non_last_axis_blocks_row_epilogue(ctx):
    # Catches allows_non_last_axis_row_epilogue, skips_prologue_fusion, skips_scalar_epilogue_fusion
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_node("sq", "mul", ("x", "x"))
    g.add_node("s", "sum", ("sq",), {"dim": 0, "keepdim": True})
    g.add_node("inv", "rsqrt", ("s",))
    g.add_node("y", "mul", ("x", "inv"))
    g.set_outputs(["y"])

    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)
    check.equal(len(plan.kernels), 2, label="dim=0 reduction gives 2 kernels ({sq, s, inv} and {y})")
    cluster_of = {n: idx for idx, k in enumerate(plan.kernels) for n in k.nodes}
    check.equal(cluster_of["sq"], cluster_of["s"], label="prologue sq fuses into dim=0 reduction")
    check.equal(cluster_of["inv"], cluster_of["s"], label="scalar epilogue inv fuses into dim=0 reduction")
    check.that(cluster_of["y"] != cluster_of["s"], "row epilogue y must not fuse into non-last-axis reduction")

    rng = np.random.default_rng(5)
    ins = {"x": (rng.standard_normal((3, 4)) + 2.0).astype(np.float32)}
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="dim=0 reduction eval_plan",
    )


@case("matmul barrier prevents cyclic merge of reduction prologue and row epilogue", public=True)
def matmul_barrier_blocks_cyclic_reduction_merge(ctx):
    # Catches skips_cycle_check_in_reduction
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("p", "relu", ("x",))
    g.add_node("r", "sum", ("p",), {"dim": -1, "keepdim": True})
    g.add_node("m", "matmul", ("p", "w"))
    g.add_node("e", "add", ("m", "r"))
    g.set_outputs(["e"])

    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)
    check.at_most("kernels", len(plan.kernels), 3, unit="kernels")
    check.equal(len(plan.kernels), 3, label="barrier prevents fusing both p and e into r")
    cluster_of = {n: idx for idx, k in enumerate(plan.kernels) for n in k.nodes}
    check.that(cluster_of["p"] != cluster_of["e"], "p and e cannot share a kernel across matmul m")

    rng = np.random.default_rng(13)
    ins = {
        "x": rng.standard_normal((4, 4)).astype(np.float32),
        "w": rng.standard_normal((4, 4)).astype(np.float32),
    }
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="barrier reduction eval_plan",
    )


@case("two dependent reductions across different axes stay separate while fusing epilogue")
def two_dependent_reductions_stay_separate(ctx):
    # Catches merges_two_reductions
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4))
    g.add_node("r1", "sum", ("x",), {"dim": -1, "keepdim": True})
    g.add_node("r2", "amax", ("r1",), {"dim": 1, "keepdim": True})
    g.add_node("out", "exp", ("r2",))
    g.set_outputs(["out"])

    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)
    check.at_most("kernels", len(plan.kernels), 2, unit="kernels")
    check.equal(len(plan.kernels), 2, label="dependent reductions r1 and r2 stay in 2 kernels")

    rng = np.random.default_rng(17)
    ins = {"x": rng.standard_normal((2, 3, 4)).astype(np.float32)}
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="two-reduction eval_plan",
    )


@case("LayerNorm fuses to 2 reduction kernels matching PyTorch")
def layernorm_two_pass_fusion(ctx):
    fg = ctx.solution

    class LNMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.linspace(0.8, 1.2, 8))
            self.beta = nn.Parameter(torch.linspace(-0.2, 0.2, 8))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            mean = x.mean(dim=-1, keepdim=True)
            diff = x - mean
            var = diff.pow(2).mean(dim=-1, keepdim=True)
            return diff * torch.rsqrt(var + 1e-5) * self.gamma + self.beta

    torch.manual_seed(42)
    x = torch.randn(2, 5, 8)
    mod = LNMod()
    g_ln, w_ln = fg.from_fx(mod, x)
    plan_ln = fg.fuse_reductions(g_ln)
    _verify_reduction_plan(fg, plan_ln)
    check.at_most("kernels", len(plan_ln.kernels), 2, unit="kernels")
    check.equal(len(plan_ln.kernels), 2, label="LayerNorm fuses to 2 reduction kernels")

    got = fg.eval_plan(plan_ln, {"x": x.numpy(), **w_ln})[0]
    exp = mod(x).detach().numpy()
    check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="LayerNorm eval_plan")


@case("full reduction (dim=None) fuses prologue, scalar epilogue, and row epilogue to 1 kernel")
def full_reduction_dim_none(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 4))
    g.add_node("sq", "mul", ("x", "x"))
    g.add_node("s", "sum", ("sq",), {"dim": None, "keepdim": False})
    g.add_node("inv", "rsqrt", ("s",))
    g.add_node("y", "mul", ("x", "inv"))
    g.set_outputs(["y"])

    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)
    check.at_most("kernels", len(plan.kernels), 1, unit="kernels")

    rng = np.random.default_rng(23)
    ins = {"x": (rng.standard_normal((3, 4)) + 1.5).astype(np.float32)}
    check.allclose(
        fg.eval_plan(plan, ins)[0],
        fg.eval_graph(g, ins)[0],
        rtol=1e-4,
        atol=1e-5,
        label="full reduction eval_plan",
    )


@case("permuted view feeding RMSNorm stays zero-copy and fuses to 1 kernel")
def permuted_view_rmsnorm(ctx):
    fg = ctx.solution

    class PermNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.linspace(0.5, 1.5, 6))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xt = x.permute(0, 2, 1)
            return xt * torch.rsqrt(xt.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.w

    torch.manual_seed(9)
    x = torch.randn(2, 6, 4)
    mod = PermNorm()
    g, weights = fg.from_fx(mod, x)
    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)
    check.at_most("kernels", len(plan.kernels), 1, unit="kernels")
    check.that("w" in plan.kernels[0].weight_inputs, "weight w tracked in reduction kernel")

    got = fg.eval_plan(plan, {"x": x.numpy(), **weights})[0]
    exp = mod(x).detach().numpy()
    check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="permuted RMSNorm eval_plan")


@case("multi-cluster cycle across two reductions blocks illegal second row-epilogue merge")
def multi_cluster_cycle_across_two_reductions(ctx):
    fg = ctx.solution
    # Branch 1: p1 -> r1 and p1 -> m1 -> e2; Branch 2: p2 -> r2 and p2 -> m2 -> e1.
    # Merging e1 into {p1, r1} and e2 into {p2, r2} are each pairwise convex,
    # yet fusing both forms a 2-cycle through m1 and m2.
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_input("y", (4, 4))
    g.add_input("w1", (4, 4), is_weight=True)
    g.add_input("w2", (4, 4), is_weight=True)
    g.add_node("p1", "relu", ("x",))
    g.add_node("r1", "sum", ("p1",), {"dim": -1, "keepdim": True})
    g.add_node("m1", "matmul", ("p1", "w1"))
    g.add_node("p2", "tanh", ("y",))
    g.add_node("r2", "sum", ("p2",), {"dim": -1, "keepdim": True})
    g.add_node("m2", "matmul", ("p2", "w2"))
    g.add_node("e1", "add", ("m2", "r1"))
    g.add_node("e2", "add", ("m1", "r2"))
    g.set_outputs(["e1", "e2"])

    plan = fg.fuse_reductions(g)
    _verify_reduction_plan(fg, plan)

    rng = np.random.default_rng(31)
    ins = {
        "x": rng.standard_normal((4, 4)).astype(np.float32),
        "y": rng.standard_normal((4, 4)).astype(np.float32),
        "w1": rng.standard_normal((4, 4)).astype(np.float32),
        "w2": rng.standard_normal((4, 4)).astype(np.float32),
    }
    for got, exp in zip(fg.eval_plan(plan, ins), fg.eval_graph(g, ins)):
        check.allclose(got, exp, rtol=1e-4, atol=1e-5, label="multi-cluster reduction cycle eval")
