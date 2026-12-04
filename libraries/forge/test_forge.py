"""Comprehensive unit, property, and live WebGPU tests for the ``forge`` compiler chain.

Each test class sets ``lesson = "<lesson-id>"`` so ``check_prefix.py`` can run
every lesson's prefix cut against its own test class and all earlier classes.
"""

from __future__ import annotations

import math

import forge
import numpy as np
import pytest

# ---- Lesson 10: forge-ssa-ir ------------------------------------------------


class Test01SsaIr:
    lesson = "forge-ssa-ir"

    def test_graph_ops_and_validation(self) -> None:
        g = forge.Graph()
        g.add_input("x", (2, 3), "float32")
        g.add_const("c", 2.0, "float32")
        g.add_node("mul1", "mul", ("x", "c"))
        g.add_node("act", "silu", ("mul1",))
        g.add_node("red", "sum", ("act",), {"dim": -1, "keepdim": True})
        g.set_outputs(["red"])
        g.validate()

        assert g.users("x") == ["mul1"]
        assert g.users("mul1") == ["act"]
        order = g.topo_sort()
        assert order.index("x") < order.index("mul1") < order.index("act") < order.index("red")

        x = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.0]], dtype=np.float32)
        out = forge.eval_graph(g, {"x": x})[0]
        scaled = x * 2.0
        expected = np.sum(scaled / (1.0 + np.exp(-scaled)), axis=-1, keepdims=True)
        np.testing.assert_allclose(out, expected, atol=1e-6, rtol=1e-6)

    def test_all_core_ops(self) -> None:
        rng = np.random.default_rng(7)
        a = rng.uniform(0.5, 2.0, size=(2, 3, 4)).astype(np.float32)
        b = rng.uniform(0.5, 2.0, size=(2, 3, 4)).astype(np.float32)

        g = forge.Graph()
        g.add_input("a", a.shape)
        g.add_input("b", b.shape)
        g.add_node("n_neg", "neg", ("a",))
        g.add_node("n_exp", "exp", ("n_neg",))
        g.add_node("n_log", "log", ("a",))
        g.add_node("n_sqrt", "sqrt", ("a",))
        g.add_node("n_rsqrt", "rsqrt", ("a",))
        g.add_node("n_relu", "relu", ("n_neg",))
        g.add_node("n_tanh", "tanh", ("a",))
        g.add_node("n_add", "add", ("a", "b"))
        g.add_node("n_sub", "sub", ("a", "b"))
        g.add_node("n_div", "div", ("a", "b"))
        g.add_const("two", 2.0)
        g.add_node("n_pow", "pow", ("a", "two"))
        g.add_node("n_gt", "gt", ("a", "b"))
        g.add_node("n_lt", "lt", ("a", "b"))
        g.add_node("n_eq", "eq", ("a", "a"))
        g.add_node("n_where", "where", ("n_gt", "a", "b"))
        g.add_node("n_amax", "amax", ("a",), {"dim": -1, "keepdim": False})
        g.add_node("n_perm", "permute", ("a",), {"dims": (0, 2, 1)})
        g.add_node("n_mm", "matmul", ("a", "n_perm"))
        g.add_node(
            "n_sl",
            "slice",
            ("a",),
            {"starts": (0, 1, 0), "stops": (2, 3, 2), "steps": (1, 1, 1)},
        )
        g.add_node("n_resh", "reshape", ("a",), {"shape": (2, 12)})
        g.add_node("n_expd", "expand", ("n_amax",), {"shape": (2, 3)})
        g.add_node("n_cont", "contiguous", ("n_perm",))
        g.set_outputs(
            [
                "n_exp",
                "n_log",
                "n_sqrt",
                "n_rsqrt",
                "n_relu",
                "n_tanh",
                "n_add",
                "n_sub",
                "n_div",
                "n_pow",
                "n_where",
                "n_mm",
                "n_sl",
                "n_resh",
                "n_expd",
                "n_cont",
                "n_eq",
                "n_lt",
            ]
        )
        outs = forge.eval_graph(g, {"a": a, "b": b})
        np.testing.assert_allclose(outs[0], np.exp(-a), atol=1e-6)
        np.testing.assert_allclose(outs[1], np.log(a), atol=1e-6)
        np.testing.assert_allclose(outs[2], np.sqrt(a), atol=1e-6)
        np.testing.assert_allclose(outs[3], 1.0 / np.sqrt(a), atol=1e-6)
        np.testing.assert_allclose(outs[4], np.maximum(-a, 0.0), atol=1e-6)
        np.testing.assert_allclose(outs[5], np.tanh(a), atol=1e-6)
        np.testing.assert_allclose(outs[6], a + b, atol=1e-6)
        np.testing.assert_allclose(outs[7], a - b, atol=1e-6)
        np.testing.assert_allclose(outs[8], a / b, atol=1e-6)
        np.testing.assert_allclose(outs[9], a**2, atol=1e-6)
        np.testing.assert_allclose(outs[10], np.where(a > b, a, b), atol=1e-6)
        np.testing.assert_allclose(outs[11], np.matmul(a, np.transpose(a, (0, 2, 1))), atol=1e-5)
        np.testing.assert_allclose(outs[12], a[:, 1:3, 0:2], atol=1e-6)
        np.testing.assert_allclose(outs[13], a.reshape(2, 12), atol=1e-6)
        np.testing.assert_allclose(outs[14], np.max(a, axis=-1), atol=1e-6)
        assert outs[15].flags.c_contiguous
        assert outs[16].dtype == np.bool_ and bool(np.all(outs[16]))
        assert outs[17].dtype == np.bool_

    def test_error_conditions(self) -> None:
        g = forge.Graph()
        g.add_input("x", (2,))
        with pytest.raises(forge.GraphError):
            g.add_input("x", (2,))
        with pytest.raises(forge.GraphError):
            g.add_node("bad", "bogus_op", ("x",))
        with pytest.raises(forge.GraphError):
            g.set_outputs(["missing"])

        # Cycle detection
        g2 = forge.Graph()
        g2.add_node("a", "neg", ("b",))
        g2.add_node("b", "neg", ("a",))
        g2.set_outputs(["a"])
        with pytest.raises(forge.GraphError):
            g2.topo_sort()


# ---- Lesson 20: forge-fx-lower ----------------------------------------------


class Test02FxLower:
    lesson = "forge-fx-lower"

    def test_rmsnorm_swiglu_and_gqa_match_pytorch(self) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class MiniRMSNorm(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(d))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight

        class MiniBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = MiniRMSNorm(16)
                self.q = nn.Linear(16, 16, bias=True)
                self.k = nn.Linear(16, 8, bias=False)
                self.v = nn.Linear(16, 8, bias=False)
                self.o = nn.Linear(16, 16, bias=True)
                self.gate = nn.Linear(16, 32, bias=False)
                self.up = nn.Linear(16, 32, bias=False)
                self.down = nn.Linear(32, 16, bias=False)
                self.register_buffer(
                    "causal", torch.triu(torch.full((32, 32), -1e9), diagonal=1)
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                B, T, C = x.shape
                h = self.norm(x)
                q = self.q(h).view(B, T, 4, 4).transpose(1, 2)
                k = self.k(h).view(B, T, 2, 4).transpose(1, 2)
                v = self.v(h).view(B, T, 2, 4).transpose(1, 2)
                k = k[:, :, None, :, :].expand(B, 2, 2, T, 4).reshape(B, 4, T, 4)
                v = v[:, :, None, :, :].expand(B, 2, 2, T, 4).reshape(B, 4, T, 4)
                scores = torch.matmul(q, k.transpose(-2, -1)) * 0.5
                scores = scores + self.causal.narrow(0, 0, T).narrow(1, 0, T)
                attn = F.softmax(scores, dim=-1)
                out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
                x = x + self.o(out)
                return x + self.down(F.silu(self.gate(x)) * self.up(x))

        torch.manual_seed(0)
        mod = MiniBlock().eval()
        x = torch.randn(2, 6, 16)
        with torch.no_grad():
            ref = mod(x).numpy()

        g, weights = forge.from_fx(mod, x)
        assert len(weights) >= 9
        assert all(g.node(w).attrs.get("is_weight") for w in weights)
        got = forge.eval_graph(g, {"x": x.numpy(), **weights})[0]
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

    def test_transpose_matmul_slice_variants(self) -> None:
        import torch
        from torch import nn

        class Variants(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                a = torch.transpose(x, 1, 2)
                b = x.transpose(1, 2)
                c = torch.matmul(x, a) + (x @ b)
                return c[:, :-1, :]

        torch.manual_seed(1)
        x = torch.randn(2, 5, 4)
        mod = Variants()
        g, weights = forge.from_fx(mod, x)
        got = forge.eval_graph(g, {"x": x.numpy(), **weights})[0]
        np.testing.assert_allclose(got, mod(x).numpy(), atol=1e-5)


# ---- Lesson 30: forge-shape-inference ---------------------------------------


class Test03ShapeInference:
    lesson = "forge-shape-inference"

    def test_broadcast_matmul_reduce_views_and_dtypes(self) -> None:
        assert forge.promote_dtype("bool", "int64") == "int64"
        assert forge.promote_dtype("int64", "float32") == "float32"
        assert forge.broadcast_shapes((2, 1, 4), (3, 1)) == (2, 3, 4)
        assert forge.infer_matmul_shape((2, 1, 5, 3), (4, 3, 7)) == (2, 4, 5, 7)
        assert forge.infer_reduce_shape((2, 3, 4), -1, True) == (2, 3, 1)
        assert forge.infer_reduce_shape((2, 3, 4), (0, 2), False) == (3,)

        g = forge.Graph()
        g.add_input("x", (2, 3, 4), "float32")
        g.add_input("i", (1, 4), "int64")
        g.add_node("p", "permute", ("x",), {"dims": (0, 2, 1)})
        g.add_node("r", "reshape", ("x",), {"shape": (2, -1)})
        g.add_node("e", "expand", ("i",), {"shape": (2, 3, 4)})
        g.add_node("add1", "add", ("x", "e"))
        g.add_node("cmp", "gt", ("x", "e"))
        g.add_node("sel", "where", ("cmp", "x", "e"))
        g.set_outputs(["p", "r", "add1", "sel"])
        forge.infer_types(g)

        assert g.node("p").type == forge.TensorType((2, 4, 3), (12, 1, 4), "float32")
        assert g.node("r").type == forge.TensorType((2, 12), (12, 1), "float32")
        assert g.node("e").type == forge.TensorType((2, 3, 4), (0, 0, 1), "int64")
        assert g.node("add1").type == forge.TensorType.contiguous((2, 3, 4), "float32")
        assert g.node("cmp").type == forge.TensorType.contiguous((2, 3, 4), "bool")
        assert g.node("sel").type == forge.TensorType.contiguous((2, 3, 4), "float32")

    def test_shape_errors(self) -> None:
        with pytest.raises(forge.ShapeError):
            forge.broadcast_shapes((2, 3), (2, 4))
        with pytest.raises(forge.ShapeError):
            forge.infer_matmul_shape((2, 3), (4, 5))
        with pytest.raises(forge.ShapeError):
            forge.infer_view_type(forge.TensorType.contiguous((2, 3)), "reshape", {"shape": (5,)})
        with pytest.raises(forge.ShapeError):
            forge.infer_view_type(
                forge.TensorType.contiguous((2, 3)), "permute", {"dims": (0, 0)}
            )


# ---- Lesson 40: forge-dce-cse -----------------------------------------------


class Test04DceCse:
    lesson = "forge-dce-cse"

    def test_dce_and_commutative_cse(self) -> None:
        g = forge.Graph()
        g.add_input("a", (4,))
        g.add_input("b", (4,))
        g.add_input("unused_in", (4,))
        g.add_node("s1", "add", ("a", "b"))
        g.add_node("s2", "add", ("b", "a"))  # commutative duplicate
        g.add_node("d1", "sub", ("a", "b"))
        g.add_node("d2", "sub", ("b", "a"))  # NOT commutative
        g.add_node("dead", "exp", ("a",))
        g.add_node("out1", "mul", ("s1", "s2"))
        g.add_node("out2", "add", ("d1", "d2"))
        g.add_node("out", "add", ("out1", "out2"))
        g.set_outputs(["out"])

        opt = forge.eliminate_common_subexpressions(forge.eliminate_dead_code(g))
        assert "dead" not in opt
        assert "unused_in" in opt  # non-weight input preserved
        assert ("s1" in opt) ^ ("s2" in opt)
        assert "d1" in opt and "d2" in opt

        vals = {
            "a": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            "b": np.array([0.5, -1.0, 2.0, 0.25], dtype=np.float32),
            "unused_in": np.zeros(4, dtype=np.float32),
        }
        np.testing.assert_allclose(forge.eval_graph(opt, vals)[0], forge.eval_graph(g, vals)[0])


# ---- Lesson 50: forge-algebraic-simplify ------------------------------------


class Test05AlgebraicSimplify:
    lesson = "forge-algebraic-simplify"

    def test_constant_folding_and_identities(self) -> None:
        g = forge.Graph()
        g.add_input("x", (2, 3))
        g.add_const("c2", 2.0)
        g.add_const("c3", 3.0)
        g.add_node("c5", "add", ("c2", "c3"))
        g.add_const("zero", 0.0)
        g.add_const("one", 1.0)
        g.add_node("t1", "add", ("x", "zero"))
        g.add_node("t2", "mul", ("t1", "one"))
        g.add_node("t3", "neg", ("t2",))
        g.add_node("t4", "neg", ("t3",))
        g.add_node("p1", "permute", ("t4",), {"dims": (1, 0)})
        g.add_node("p2", "permute", ("p1",), {"dims": (1, 0)})
        g.add_node("y", "add", ("p2", "c5"))
        g.set_outputs(["y"])

        opt = forge.simplify_algebra(g)
        assert len([n for n in opt.nodes.values() if n.op not in ("input", "const")]) == 1
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        np.testing.assert_allclose(forge.eval_graph(opt, {"x": x})[0], x + 5.0)

    def test_ieee_nan_inf_guard_on_zero_folds(self) -> None:
        g = forge.Graph()
        g.add_input("x", (3,))
        g.add_const("zero", 0.0)
        g.add_node("m", "mul", ("x", "zero"))
        g.add_node("s", "sub", ("x", "x"))
        g.set_outputs(["m", "s"])

        safe = forge.simplify_algebra(g, assume_finite=False)
        x_inf = np.array([1.0, np.inf, np.nan], dtype=np.float32)
        with np.errstate(invalid="ignore"):
            m_out, s_out = forge.eval_graph(safe, {"x": x_inf})
        assert np.isnan(m_out[1]) and np.isnan(m_out[2])
        assert np.isnan(s_out[1]) and np.isnan(s_out[2])

        fast = forge.simplify_algebra(g, assume_finite=True)
        m_fast, s_fast = forge.eval_graph(fast, {"x": x_inf})
        np.testing.assert_array_equal(m_fast, np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(s_fast, np.zeros(3, dtype=np.float32))


# ---- Lesson 60: forge-view-folding ------------------------------------------


class Test06ViewFolding:
    lesson = "forge-view-folding"

    def test_view_descriptor_composition_and_fold_views(self) -> None:
        v0 = forge.ViewDescriptor.contiguous((2, 3, 4))
        assert v0.is_contiguous()
        assert v0.coalesce_axes().shape == (24,)

        vp = v0.compose_permute((0, 2, 1))
        assert not vp.is_contiguous()
        assert vp.try_compose_reshape((2, 12)) is None
        assert vp.try_compose_reshape((2, 4, 3, 1)) is not None

        vs = v0.compose_slice((0, 1, 0), (2, 3, 4), (1, 1, 2))
        assert vs.offset == 4 and vs.shape == (2, 2, 2) and vs.strides == (12, 4, 2)

        ve = forge.ViewDescriptor.contiguous((1, 4)).compose_expand((3, 4))
        assert ve.strides == (0, 1)

        # Graph with one redundant contiguous and one required contiguous
        g = forge.Graph()
        g.add_input("x", (2, 3, 4))
        g.add_node("c_red", "contiguous", ("x",))  # redundant
        g.add_node("p", "permute", ("c_red",), {"dims": (0, 2, 1)})
        g.add_node("r", "reshape", ("p",), {"shape": (2, 12)})  # needs copy!
        g.set_outputs(["r"])

        folded = forge.fold_views(g)
        contig_nodes = [n for n in folded.nodes.values() if n.op == "contiguous"]
        assert len(contig_nodes) == 1
        assert "c_red" not in folded

        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        np.testing.assert_array_equal(
            forge.eval_graph(folded, {"x": x})[0],
            forge.eval_graph(g, {"x": x})[0],
        )


# ---- Lesson 70: forge-symbolic-shapes ---------------------------------------


class Test07SymbolicShapes:
    lesson = "forge-symbolic-shapes"

    def test_zero_one_specialization_and_guards(self) -> None:
        env = forge.ShapeEnv()
        d0 = env.bind_dim("s0", 0)
        d1 = env.bind_dim("s1", 1)
        d8 = env.bind_dim("s2", 8)
        assert d0 == 0 and d1 == 1
        assert isinstance(d8, forge.SymDim) and d8.eval({"s2": 16}) == 16
        assert (d8 * 2 + 4).eval({"s2": 5}) == 14

        assert forge.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 32})
        assert not forge.check_guards(env.guards, {"s0": 0, "s1": 2, "s2": 32})
        assert not forge.check_guards(env.guards, {"s0": 0, "s1": 1, "s2": 1})

    def test_symbolic_graph_guards_with_static_weights(self) -> None:
        g = forge.Graph()
        g.add_input("x", (2, 8, 16), is_weight=False)
        g.add_input("w", (16, 32), is_weight=True)
        g.add_node("y", "matmul", ("x", "w"))
        g.set_outputs(["y"])

        env = forge.ShapeEnv()
        sym = forge.infer_symbolic_shapes(g, env)
        assert sym["y"][-1] == 32
        assert forge.check_guards(env.guards, {"x": (4, 64, 16)})
        assert not forge.check_guards(env.guards, {"x": (1, 64, 16)})
        assert not forge.check_guards(env.guards, {"x": (4, 64, 12)})

    def test_guard_missing_rhs_symbol(self) -> None:
        g = forge.Guard("a_0 == b_0", "a_0", "==", 0, rhs_symbol="b_0")
        assert g.check({"a_0": 4}) is False
        assert g.check({"a_0": 4, "b_0": 4}) is True
        assert g.check({"a_0": 4, "b_0": 8}) is False
        assert forge.check_guards([g], {"a": (4,)}) is False


# ---- Lesson 80: forge-mincut-partition --------------------------------------


class Test08MincutPartition:
    lesson = "forge-mincut-partition"

    def test_edmonds_karp_and_mincut_remat(self) -> None:
        caps = {
            "s": {"a": 10.0, "b": 5.0},
            "a": {"b": 15.0, "t": 5.0},
            "b": {"t": 10.0},
            "t": {},
        }
        flow, src_side = forge.edmonds_karp(caps, "s", "t")
        assert math.isclose(flow, 15.0)
        assert "s" in src_side and "t" not in src_side

        # Joint graph: x (16 B) -> expand to h (64 B) -> relu z (64 B) -> sum loss
        # Backward uses z and tangent dy. Min-cut must save x (16 B), NOT h or z (64 B)!
        g = forge.Graph()
        g.add_input("x", (1, 4))  # 16 B
        g.add_input("dy", (4, 4))  # tangent
        g.add_node("h", "expand", ("x",), {"shape": (4, 4)})
        g.add_node("z", "relu", ("h",))
        g.add_node("loss", "sum", ("z",), {"dim": None, "keepdim": False})
        # Fake backward gradient using z and dy
        g.add_node("dz", "mul", ("z", "dy"))
        g.add_node("dx", "sum", ("dz",), {"dim": 0, "keepdim": True})
        g.set_outputs(["loss", "dx"])

        fwd, bwd, saved = forge.mincut_partition(g, ["x"], ["dy"])
        assert saved == ["x"]
        assert "z" in bwd  # recomputed in backward!

        x = np.array([[1.0, -2.0, 3.0, -0.5]], dtype=np.float32)
        dy = np.ones((4, 4), dtype=np.float32)
        joint_loss, joint_dx = forge.eval_graph(g, {"x": x, "dy": dy})
        fwd_res = forge.eval_graph(fwd, {"x": x})
        saved_map = dict(zip(saved, fwd_res[1:]))
        bwd_dx = forge.eval_graph(bwd, {**saved_map, "dy": dy})[0]
        np.testing.assert_allclose(fwd_res[0], joint_loss)
        np.testing.assert_allclose(bwd_dx, joint_dx)

    def test_banned_matmul_is_never_recomputed(self) -> None:
        g = forge.Graph()
        g.add_input("x", (2, 4))
        g.add_input("w", (4, 8), is_weight=True)
        g.add_input("dy", (2, 8))
        g.add_node("mm", "matmul", ("x", "w"))  # banned, 64 B (larger than x 32 B!)
        g.add_node("act", "relu", ("mm",))
        g.add_node("out", "sum", ("act",), {"dim": None, "keepdim": False})
        g.add_node("grad", "mul", ("act", "dy"))
        g.set_outputs(["out", "grad"])

        _, bwd, saved = forge.mincut_partition(g, ["x", "w"], ["dy"], banned_ops=("matmul",))
        assert "mm" in saved or "act" in saved
        assert not any(n.op == "matmul" for n in bwd.nodes.values())


# ---- Lesson 90: forge-fusion-legality ---------------------------------------


class Test09FusionLegality:
    lesson = "forge-fusion-legality"

    def test_diamond_cycle_rejection_and_sibling_allowance(self) -> None:
        g = forge.Graph()
        g.add_input("x", (4, 4))
        g.add_input("w", (4, 4), is_weight=True)
        g.add_node("p", "relu", ("x",))
        g.add_node("m", "matmul", ("p", "w"))
        g.add_node("c", "add", ("p", "m"))  # diamond p -> m -> c and p -> c
        g.add_node("sib", "exp", ("p",))
        g.set_outputs(["c", "sib"])

        rmap = forge.ReachabilityMap.from_graph(g)
        assert rmap.is_reachable("p", "c")
        assert not rmap.is_reachable("c", "p")
        # Fusing p and c without m creates cycle {p,c} -> m -> {p,c}
        assert not forge.can_fuse_clusters(g, {"p"}, {"c"}, rmap)
        # Fusing p and sib is legal (no external path between them)
        assert forge.can_fuse_clusters(g, {"p"}, {"sib"}, rmap)
        # Fusing m and c is legal
        assert forge.can_fuse_clusters(g, {"m"}, {"c"}, rmap)
        assert not forge.check_partition_acyclic(g, [{"p", "c"}, {"m"}])
        assert forge.check_partition_acyclic(g, [{"p", "sib"}, {"m", "c"}])


# ---- Lesson 100: forge-elementwise-fusion -----------------------------------


class Test10ElementwiseFusion:
    lesson = "forge-elementwise-fusion"

    def test_vertical_and_horizontal_fusion(self) -> None:
        g = forge.Graph()
        g.add_input("x", (3, 5))
        g.add_node("a", "relu", ("x",))
        g.add_node("b", "exp", ("a",))
        g.add_node("c", "tanh", ("b",))  # vertical chain a -> b -> c
        g.add_node("d", "neg", ("x",))  # sibling sharing x
        g.set_outputs(["c", "d"])

        plan = forge.fuse_elementwise(g)
        assert len(plan.kernels) == 1
        assert set(plan.kernels[0].outputs) == {"c", "d"}

        x = np.linspace(-1.0, 1.0, 15, dtype=np.float32).reshape(3, 5)
        for got, exp in zip(forge.eval_plan(plan, {"x": x}), forge.eval_graph(g, {"x": x})):
            np.testing.assert_allclose(got, exp, atol=1e-6)


# ---- Lesson 110: forge-reduction-fusion -------------------------------------


class Test11ReductionFusion:
    lesson = "forge-reduction-fusion"

    def test_rmsnorm_and_softmax_reduction_fusion(self) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class NormMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.ones(16))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.w

        class SoftmaxMod(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return F.softmax(x, dim=-1)

        torch.manual_seed(0)
        x = torch.randn(2, 4, 16)

        g_norm, w_norm = forge.from_fx(NormMod(), x)
        plan_norm = forge.fuse_reductions(g_norm)
        assert len(plan_norm.kernels) == 1
        np.testing.assert_allclose(
            forge.eval_plan(plan_norm, {"x": x.numpy(), **w_norm})[0],
            forge.eval_graph(g_norm, {"x": x.numpy(), **w_norm})[0],
            atol=1e-5,
        )

        g_sm, _ = forge.from_fx(SoftmaxMod(), x)
        plan_sm = forge.fuse_reductions(g_sm)
        # Two dependent reductions (amax then sum) cannot merge into one pass -> 2 kernels
        assert len(plan_sm.kernels) == 2
        np.testing.assert_allclose(
            forge.eval_plan(plan_sm, {"x": x.numpy()})[0],
            F.softmax(x, dim=-1).numpy(),
            atol=1e-5,
        )


# ---- Lesson 120: forge-matmul-epilogue --------------------------------------


class Test12MatmulEpilogue:
    lesson = "forge-matmul-epilogue"

    def test_matmul_epilogue_and_no_matmul_to_matmul_fusion(self) -> None:
        g = forge.Graph()
        g.add_input("x", (4, 8))
        g.add_input("w1", (8, 8), is_weight=True)
        g.add_input("b1", (8,), is_weight=True)
        g.add_input("w2", (8, 8), is_weight=True)
        g.add_node("m1", "matmul", ("x", "w1"))
        g.add_node("a1", "add", ("m1", "b1"))
        g.add_node("s1", "silu", ("a1",))
        g.add_node("r1", "add", ("s1", "x"))
        g.add_node("m2", "matmul", ("r1", "w2"))
        g.set_outputs(["m2"])

        plan = forge.build_fused_plan(g)
        assert len(plan.kernels) == 2
        assert plan.kernels[0].kind == "matmul"
        assert plan.kernels[1].kind == "matmul"
        assert set(plan.kernels[0].nodes) == {"m1", "a1", "s1", "r1"}

        rng = np.random.default_rng(1)
        ins = {
            "x": rng.standard_normal((4, 8)).astype(np.float32),
            "w1": rng.standard_normal((8, 8)).astype(np.float32),
            "b1": rng.standard_normal((8,)).astype(np.float32),
            "w2": rng.standard_normal((8, 8)).astype(np.float32),
        }
        np.testing.assert_allclose(
            forge.eval_plan(plan, ins)[0], forge.eval_graph(g, ins)[0], atol=1e-5
        )

    def test_schedule_kernels_respects_dependencies(self) -> None:
        g = forge.Graph()
        g.add_input("x", (8, 8))
        g.add_input("w1", (8, 32), is_weight=True)
        g.add_input("w2", (32, 8), is_weight=True)
        g.add_input("w3", (8, 8), is_weight=True)
        g.add_node("big", "matmul", ("x", "w1"))  # large intermediate (8, 32)
        g.add_node("small_a", "matmul", ("big", "w2"))  # frees big -> (8, 8)
        g.add_node("small_b", "matmul", ("x", "w3"))  # (8, 8)
        g.add_node("out", "add", ("small_a", "small_b"))
        g.set_outputs(["out"])

        plan = forge.build_fused_plan(g)
        rng = np.random.default_rng(2)
        ins = {
            "x": rng.standard_normal((8, 8)).astype(np.float32),
            "w1": rng.standard_normal((8, 32)).astype(np.float32),
            "w2": rng.standard_normal((32, 8)).astype(np.float32),
            "w3": rng.standard_normal((8, 8)).astype(np.float32),
        }
        np.testing.assert_allclose(
            forge.eval_plan(plan, ins)[0], forge.eval_graph(g, ins)[0], atol=1e-5
        )


# ---- Lesson 130: forge-liveness ---------------------------------------------


class Test13Liveness:
    lesson = "forge-liveness"

    def test_liveness_view_aliasing_and_output_extension(self) -> None:
        g = forge.Graph()
        g.add_input("x", (4, 4))
        g.add_input("w", (4, 4), is_weight=True)
        g.add_node("m1", "matmul", ("x", "w"))
        g.add_node("v1", "permute", ("m1",), {"dims": (1, 0)})
        g.add_node("m2", "matmul", ("m1", "w"))
        g.add_node("out", "add", ("m2", "v1"))
        g.set_outputs(["out"])

        plan = forge.build_fused_plan(g)
        ivs = {iv.name: iv for iv in forge.compute_liveness(plan)}
        assert "w" not in ivs  # weight excluded
        # m1 is read by m2 (step 1) AND via view v1 in step 1 (fused epilogue)
        assert ivs["m1"].death >= 1
        assert ivs["out"].death == len(plan.kernels)
        assert forge.peak_live_bytes(list(ivs.values())) >= 64


# ---- Lesson 140: forge-memory-planner ---------------------------------------


class Test14MemoryPlanner:
    lesson = "forge-memory-planner"

    def test_decreasing_size_best_fit_reuse(self) -> None:
        assert forge.align_up(0, 256) == 0
        assert forge.align_up(1, 256) == 256
        assert forge.align_up(256, 256) == 256
        assert forge.align_up(257, 256) == 512

        # Chain of 6 sequential 1024-byte buffers: only 2 live at a time!
        ivs = [
            forge.LiveInterval(f"t{i}", birth=i, death=i + 1, nbytes=1024, root=f"t{i}")
            for i in range(6)
        ]
        plan = forge.plan_arena(ivs, align=256)
        assert forge.verify_arena_plan(ivs, plan)
        assert plan.naive_bytes == 6 * 1024
        assert plan.total_bytes <= 2 * 1024


# ---- Lesson 150: forge-rematerialization ------------------------------------


class Test15Rematerialization:
    lesson = "forge-rematerialization"

    def test_budgeted_remat_respects_budget_and_matches_eval(self) -> None:
        # Chain x -> h1 -> h2 -> h3 -> h4, plus output = h1 + h4 (skip connection!)
        g = forge.Graph()
        g.add_input("x", (16,))  # 64 B
        g.add_node("h1", "silu", ("x",))
        g.add_node("h2", "tanh", ("h1",))
        g.add_node("h3", "relu", ("h2",))
        g.add_node("h4", "exp", ("h3",))
        g.add_node("out", "add", ("h1", "h4"))
        g.set_outputs(["out"])

        # Budget = 256 B (4 tensors: input x + 3 intermediates)
        sched = forge.schedule_with_budget(g, memory_budget_bytes=256)
        peak, _ = forge.verify_remat_schedule(g, sched, memory_budget_bytes=256)
        assert peak <= 256

        x = np.linspace(-0.5, 0.5, 16, dtype=np.float32)
        np.testing.assert_allclose(
            forge.eval_remat_schedule(g, sched, {"x": x})[0],
            forge.eval_graph(g, {"x": x})[0],
            atol=1e-6,
        )

        # Impossibly small budget (smaller than input + 1 intermediate = 128 B)
        with pytest.raises(forge.MemoryBudgetError):
            forge.schedule_with_budget(g, memory_budget_bytes=96)


# ---- Lesson 160: forge-index-lowering ---------------------------------------


class Test16IndexLowering:
    lesson = "forge-index-lowering"

    def test_contiguous_broadcast_and_strided_index_lowering(self) -> None:
        v_contig = forge.ViewDescriptor.contiguous((4, 8))
        assert forge.lower_index_expr(v_contig, "idx") == "idx"

        v_off = forge.ViewDescriptor(offset=16, shape=(4, 8), strides=(8, 1))
        assert forge.lower_index_expr(v_off, "idx") == "(16u + idx)"

        # Permuted + sliced + expanded views verified exhaustively at every linear index
        cases = [
            forge.ViewDescriptor.contiguous((2, 3, 4)).compose_permute((0, 2, 1)),
            forge.ViewDescriptor.contiguous((3, 5, 4)).compose_slice(
                (1, 1, 0), (3, 5, 4), (1, 2, 1)
            ),
            forge.lower_broadcast_view(forge.ViewDescriptor.contiguous((1, 4)), (3, 2, 4)),
            forge.lower_broadcast_view(forge.ViewDescriptor.contiguous((3, 1)), (3, 5)),
        ]
        for vd in cases:
            expr = forge.lower_index_expr(vd, "idx")
            for idx in range(vd.numel):
                rem = idx
                expected = vd.offset
                for d in range(len(vd.shape) - 1, -1, -1):
                    coord = rem % vd.shape[d]
                    rem //= vd.shape[d]
                    expected += coord * vd.strides[d]
                assert forge.eval_index_expr(expr, idx, "idx") == expected

    def test_eval_index_expr_rejects_bool_and_syntax_errors(self) -> None:
        for bad in ("True", "False", "idx + True", "idx +", "(idx * 2u"):
            with pytest.raises(ValueError):
                forge.eval_index_expr(bad, 3, "idx")


# ---- Lesson 170: forge-wgsl-elementwise -------------------------------------


class Test17WgslElementwise:
    lesson = "forge-wgsl-elementwise"

    def test_fused_elementwise_with_views_and_safe_math_on_gpu(self) -> None:
        g = forge.Graph()
        g.add_input("x", (3, 4))
        g.add_input("b", (4,), is_weight=True)
        g.add_const("two", 2.0)
        g.add_node("xt", "permute", ("x",), {"dims": (1, 0)})
        g.add_node("xtr", "permute", ("xt",), {"dims": (1, 0)})
        g.add_node("sq", "pow", ("xtr", "two"))  # negative x squared must NOT NaN!
        g.add_node("s", "add", ("sq", "b"))
        g.add_node("y", "silu", ("s",))
        g.add_node("z", "tanh", ("s",))
        g.set_outputs(["y", "z"])

        plan = forge.fuse_elementwise(g)
        assert len(plan.kernels) == 1
        k = plan.kernels[0]

        wgsl = forge.emit_elementwise_wgsl(k)
        arena_offsets = {"x": 0, "y": 256, "z": 512}
        weight_offsets = {"b": 0}
        params_bytes, wg = forge.pack_elementwise_params(k, arena_offsets, weight_offsets)

        x = np.array(
            [[-2.5, -1.0, 0.5, 50.0], [1.2, -3.4, 0.0, -50.0], [0.25, 2.0, -0.75, 1.5]],
            dtype=np.float32,
        )
        b = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)

        arena = np.zeros(256, dtype=np.float32)
        arena[:12] = x.reshape(-1)
        out_arena = forge.run_wgsl_kernel(wgsl, arena, b, params_bytes, wg)

        y_gpu = out_arena[64 : 64 + 12].reshape(3, 4)
        z_gpu = out_arena[128 : 128 + 12].reshape(3, 4)
        y_ref, z_ref = forge.eval_plan(plan, {"x": x, "b": b})
        np.testing.assert_allclose(y_gpu, y_ref, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(z_gpu, z_ref, atol=1e-5, rtol=1e-5)

    def test_where_comparison_on_gpu(self) -> None:
        g = forge.Graph()
        g.add_input("a", (2, 8))
        g.add_input("b", (2, 8))
        g.add_node("cond", "gt", ("a", "b"))
        g.add_node("out", "where", ("cond", "a", "b"))
        g.set_outputs(["out"])

        plan = forge.fuse_elementwise(g)
        k = plan.kernels[0]
        wgsl = forge.emit_elementwise_wgsl(k)
        offs = {"a": 0, "b": 256, "out": 512}
        p_bytes, wg = forge.pack_elementwise_params(k, offs)
        rng = np.random.default_rng(4)
        a = rng.standard_normal((2, 8)).astype(np.float32)
        b = rng.standard_normal((2, 8)).astype(np.float32)
        arena = np.zeros(256, dtype=np.float32)
        arena[:16] = a.reshape(-1)
        arena[64:80] = b.reshape(-1)
        out_arena = forge.run_wgsl_kernel(wgsl, arena, np.zeros(4, np.float32), p_bytes, wg)
        got = out_arena[128:144].reshape(2, 8)
        np.testing.assert_allclose(got, np.where(a > b, a, b), atol=1e-6)


# ---- Lesson 180: forge-wgsl-reduction ---------------------------------------


class Test18WgslReduction:
    lesson = "forge-wgsl-reduction"

    def test_rmsnorm_and_softmax_on_gpu(self) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class BigRMSNorm(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.linspace(0.5, 1.5, d))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * self.weight

        torch.manual_seed(3)
        x = torch.randn(2, 5, 192)  # reduce_size=192 > WG=64 exercises strided loop!
        mod = BigRMSNorm(192)
        with torch.no_grad():
            ref = mod(x).numpy()

        g, weights = forge.from_fx(mod, x)
        plan = forge.fuse_reductions(g)
        assert len(plan.kernels) == 1
        k = plan.kernels[0]

        wgsl = forge.emit_reduction_wgsl(k)
        liveness = forge.compute_liveness(plan)
        ap = forge.plan_arena(liveness, align=256)
        w_name = next(iter(weights))
        p_bytes, wg = forge.pack_reduction_params(k, ap.offsets, {w_name: 0})

        arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
        x_np = x.numpy().reshape(-1)
        x_off = ap.offsets["x"] // 4
        arena[x_off : x_off + x_np.size] = x_np
        out_arena = forge.run_wgsl_kernel(wgsl, arena, weights[w_name], p_bytes, wg)
        out_off = ap.offsets[plan.outputs[0]] // 4
        got = out_arena[out_off : out_off + x_np.size].reshape(x.shape)
        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)

        # Extreme-logit Softmax test (validates max-subtraction stability on Metal)
        class SM(nn.Module):
            def forward(self, z: torch.Tensor) -> torch.Tensor:
                return F.softmax(z, dim=-1)

        logits = torch.randn(2, 3, 96) * 50.0
        g_sm, _ = forge.from_fx(SM(), logits)
        plan_sm = forge.fuse_reductions(g_sm)
        liv_sm = forge.compute_liveness(plan_sm)
        ap_sm = forge.plan_arena(liv_sm, align=256)
        arena_sm = np.zeros(ap_sm.total_bytes // 4, dtype=np.float32)
        z_off = ap_sm.offsets["z"] // 4
        arena_sm[z_off : z_off + logits.numel()] = logits.numpy().reshape(-1)
        for ks in plan_sm.kernels:
            ws = forge.emit_reduction_wgsl(ks)
            ps, wgs = forge.pack_reduction_params(ks, ap_sm.offsets, {})
            arena_sm = forge.run_wgsl_kernel(ws, arena_sm, np.zeros(4, np.float32), ps, wgs)
        o_off = ap_sm.offsets[plan_sm.outputs[0]] // 4
        sm_got = arena_sm[o_off : o_off + logits.numel()].reshape(logits.shape)
        np.testing.assert_allclose(sm_got, F.softmax(logits, dim=-1).numpy(), atol=1e-5)

    def test_non_last_axis_reduction_on_gpu(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.standard_normal((2, 9, 5)).astype(np.float32)
        g = forge.Graph()
        g.add_input("x", x.shape)
        g.add_node("s", "sum", ("x",), {"dim": 1, "keepdim": False})
        g.set_outputs(["s"])

        plan = forge.fuse_reductions(g)
        k = plan.kernels[0]
        liv = forge.compute_liveness(plan)
        ap = forge.plan_arena(liv, align=256)
        wgsl = forge.emit_reduction_wgsl(k)
        p_bytes, wg = forge.pack_reduction_params(k, ap.offsets)
        arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
        arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)
        out_arena = forge.run_wgsl_kernel(wgsl, arena, np.zeros(4, np.float32), p_bytes, wg)
        got = out_arena[ap.offsets["s"] // 4 : ap.offsets["s"] // 4 + 10].reshape(2, 5)
        np.testing.assert_allclose(got, x.sum(axis=1), atol=1e-5)


# ---- Lesson 190: forge-wgsl-matmul ------------------------------------------


class Test19WgslMatmul:
    lesson = "forge-wgsl-matmul"

    def test_non_multiple_matmul_with_fused_epilogue_and_batched_transposed(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.standard_normal((37, 53)).astype(np.float32)
        w = rng.standard_normal((29, 53)).astype(np.float32)  # transposed via permute!
        b = rng.standard_normal((29,)).astype(np.float32)
        res = rng.standard_normal((37, 29)).astype(np.float32)

        g = forge.Graph()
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

        plan = forge.build_fused_plan(g)
        assert len(plan.kernels) == 1
        k = plan.kernels[0]

        liv = forge.compute_liveness(plan)
        ap = forge.plan_arena(liv, align=256)
        w_off = 0
        b_off = forge.align_up(w.nbytes, 256)
        w_blob = np.zeros((b_off + forge.align_up(b.nbytes, 256)) // 4, dtype=np.float32)
        w_blob[: w.size] = w.reshape(-1)
        w_blob[b_off // 4 : b_off // 4 + b.size] = b.reshape(-1)

        wgsl = forge.emit_matmul_wgsl(k)
        p_bytes, wg = forge.pack_matmul_params(k, ap.offsets, {"w": w_off, "b": b_off})

        arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
        arena[ap.offsets["x"] // 4 : ap.offsets["x"] // 4 + x.size] = x.reshape(-1)
        arena[ap.offsets["res"] // 4 : ap.offsets["res"] // 4 + res.size] = res.reshape(-1)
        out_arena = forge.run_wgsl_kernel(wgsl, arena, w_blob, p_bytes, wg)
        o_off = ap.offsets["out"] // 4
        got = out_arena[o_off : o_off + res.size].reshape(res.shape)
        expected = forge.eval_graph(g, {"x": x, "res": res, "w": w, "b": b})[0]
        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)

    def test_batched_4d_strided_qkt_with_causal_bias_on_gpu(self) -> None:
        rng = np.random.default_rng(21)
        q_raw = rng.standard_normal((2, 19, 4, 16)).astype(np.float32)
        k_raw = rng.standard_normal((2, 19, 4, 16)).astype(np.float32)
        causal = np.triu(np.full((32, 32), -1e9, dtype=np.float32), k=1)

        g = forge.Graph()
        g.add_input("q_raw", q_raw.shape)
        g.add_input("k_raw", k_raw.shape)
        g.add_input("causal", causal.shape, is_weight=True)
        g.add_const("scale", 0.25)
        g.add_node("q", "permute", ("q_raw",), {"dims": (0, 2, 1, 3)})
        g.add_node("k", "permute", ("k_raw",), {"dims": (0, 2, 3, 1)})
        g.add_node("mm", "matmul", ("q", "k"))
        g.add_node("sc", "mul", ("mm", "scale"))
        g.add_node(
            "cs", "slice", ("causal",), {"starts": (0, 0), "stops": (19, 19), "steps": (1, 1)}
        )
        g.add_node("out", "add", ("sc", "cs"))
        g.set_outputs(["out"])

        plan = forge.build_fused_plan(g)
        assert len(plan.kernels) == 1
        k = plan.kernels[0]
        liv = forge.compute_liveness(plan)
        ap = forge.plan_arena(liv, align=256)
        wgsl = forge.emit_matmul_wgsl(k)
        p_bytes, wg = forge.pack_matmul_params(k, ap.offsets, {"causal": 0})
        arena = np.zeros(ap.total_bytes // 4, dtype=np.float32)
        arena[ap.offsets["q_raw"] // 4 : ap.offsets["q_raw"] // 4 + q_raw.size] = q_raw.reshape(-1)
        arena[ap.offsets["k_raw"] // 4 : ap.offsets["k_raw"] // 4 + k_raw.size] = k_raw.reshape(-1)
        out_arena = forge.run_wgsl_kernel(wgsl, arena, causal.reshape(-1), p_bytes, wg)
        out_sz = 2 * 4 * 19 * 19
        got = out_arena[ap.offsets["out"] // 4 : ap.offsets["out"] // 4 + out_sz].reshape(
            2, 4, 19, 19
        )
        expected = forge.eval_graph(g, {"q_raw": q_raw, "k_raw": k_raw, "causal": causal})[0]
        np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-4)


# ---- Lesson 200: forge-arena-runtime ----------------------------------------


class Test20ArenaRuntime:
    lesson = "forge-arena-runtime"

    def test_single_arena_and_pipeline_cache(self) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class MLP(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(32, 64)
                self.fc2 = nn.Linear(64, 32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.fc2(F.silu(self.fc1(x)))

        torch.manual_seed(5)
        mod = MLP().eval()
        x = torch.randn(2, 16, 32)
        with torch.no_grad():
            ref = mod(x).numpy()

        g, weights = forge.from_fx(mod, x)
        plan = forge.build_fused_plan(g)
        rt = forge.ArenaRuntime()
        compiled = rt.compile_plan(plan, weights)
        assert rt.stats.arena_allocations == 1
        pipes_first = rt.stats.pipelines_compiled

        got = rt.run(compiled, {"x": x.numpy()})[0]
        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

        # Recompiling identical plan hits pipeline cache (0 new shader compiles)
        compiled2 = rt.compile_plan(plan, weights)
        assert rt.stats.pipelines_compiled == pipes_first
        got2 = rt.run(compiled2, {"x": x.numpy()})[0]
        np.testing.assert_allclose(got2, ref, atol=1e-4, rtol=1e-4)


# ---- Lesson 210: forge-torch-compile ----------------------------------------


class Test21TorchCompile:
    lesson = "forge-torch-compile"

    def test_guard_cache_hit_dynamic_shapes_and_guard_failure(self) -> None:
        import torch
        import torch.nn.functional as F
        from torch import nn

        class SwiGLU(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.w1 = nn.Linear(32, 64)
                self.w2 = nn.Linear(32, 64)
                self.w3 = nn.Linear(64, 32)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.w3(F.silu(self.w1(x)) * self.w2(x))

        torch.manual_seed(8)
        mod = SwiGLU().eval()
        compiled = forge.compile(mod)

        # First call: compiles with guards B >= 2, T >= 2, C == 32
        x1 = torch.randn(2, 16, 32)
        y1 = compiled(x1)
        assert compiled.stats.compiles == 1
        assert compiled.stats.cache_hits == 0
        pipes_after_first = compiled.runtime.stats.pipelines_compiled
        with torch.no_grad():
            torch.testing.assert_close(y1, mod(x1), atol=1e-4, rtol=1e-4)

        # Second call with DIFFERENT B and T (both >= 2): guard hit, 0 shader recompiles!
        x2 = torch.randn(3, 24, 32)
        y2 = compiled(x2)
        assert compiled.stats.compiles == 1
        assert compiled.stats.cache_hits == 1
        assert compiled.runtime.stats.pipelines_compiled == pipes_after_first
        with torch.no_grad():
            torch.testing.assert_close(y2, mod(x2), atol=1e-4, rtol=1e-4)

        # Third call with B == 1: guard B >= 2 fails -> recompiles specialized B == 1!
        x3 = torch.randn(1, 16, 32)
        y3 = compiled(x3)
        assert compiled.stats.guard_failures == 1
        assert compiled.stats.compiles == 2
        with torch.no_grad():
            torch.testing.assert_close(y3, mod(x3), atol=1e-4, rtol=1e-4)


# ---- Lesson 220: forge-capstone-transformer ---------------------------------


class Test22CapstoneTransformer:
    lesson = "forge-capstone-transformer"

    def test_end_to_end_transformer_block_capstone(self) -> None:
        import torch

        block = forge.build_transformer_block(
            dim=128, n_heads=4, n_kv_heads=2, hidden_dim=384, max_seq_len=256, seed=42
        )
        torch.manual_seed(123)
        x = torch.randn(2, 64, 128, dtype=torch.float32)
        x_dyn = torch.randn(2, 96, 128, dtype=torch.float32)

        rep = forge.compile_and_benchmark(block, x, x_dynamic=x_dyn, warmup=3, iters=20)
        assert rep.max_abs_err < 1e-4, f"max_abs_err too high: {rep.max_abs_err}"
        assert rep.dynamic_max_abs_err < 1e-4, f"dyn err too high: {rep.dynamic_max_abs_err}"
        assert rep.dispatch_reduction >= 3.0, f"dispatch_reduction={rep.dispatch_reduction:.2f}x"
        assert rep.arena_savings >= 0.30, f"arena_savings={rep.arena_savings:.2%}"
        assert rep.pipelines_after_dynamic == rep.pipelines_before_dynamic
        assert rep.compiles_after_dynamic == 1
        assert rep.speedup > 1.15, f"expected GPU speedup, got {rep.speedup:.2f}x"
