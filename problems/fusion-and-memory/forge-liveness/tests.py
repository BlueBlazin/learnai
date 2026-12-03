"""Tests for forge-liveness, a lesson of the chain `forge`."""

import numpy as np

from learnai.judge import case, check


def _check_liveness_invariants(fg, plan, intervals):
    """Verify mathematical liveness invariants on any KernelPlan."""
    g = plan.graph
    num_steps = len(plan.kernels)
    by_name = {}
    for iv in intervals:
        check.that(iv.name not in by_name, f"duplicate LiveInterval for {iv.name!r}")
        check.equal(iv.root, iv.name, label=f"root matches name for {iv.name!r}")
        check.that(
            0 <= iv.birth <= iv.death <= num_steps,
            f"interval {iv} out of bounds [0, {num_steps}]",
        )
        nd = g.nodes[iv.name]
        check.that(
            not nd.attrs.get("is_weight", False) and nd.op != "const",
            f"immutable weight or const {iv.name!r} must not appear in liveness",
        )
        expected_bytes = nd.type.nbytes if nd.type is not None else 0
        check.equal(iv.nbytes, expected_bytes, label=f"nbytes for {iv.name!r}")
        by_name[iv.name] = iv

    # Canonical sort order (birth, name)
    keys = [(iv.birth, iv.name) for iv in intervals]
    check.equal(keys, sorted(keys), label="intervals sorted by (birth, name)")

    # Every runtime input must be live at step 0
    for inp in g.inputs:
        if not g.nodes[inp].attrs.get("is_weight", False):
            check.that(inp in by_name, f"runtime input {inp!r} missing from liveness")
            check.equal(by_name[inp].birth, 0, label=f"runtime input {inp!r} birth")

    # Every kernel input and output root must be live at its step
    for step, k in enumerate(plan.kernels):
        for inp in k.inputs:
            root = fg.resolve_buffer_root(g, inp)
            nd = g.nodes[root]
            if nd.attrs.get("is_weight", False) or nd.op == "const":
                check.that(root not in by_name, f"immutable {root!r} must be excluded")
                continue
            check.that(root in by_name, f"kernel input root {root!r} missing from liveness")
            iv = by_name[root]
            check.that(
                iv.birth <= step <= iv.death,
                f"input root {root!r} [{iv.birth}, {iv.death}] not live at step {step}",
            )
        for out in k.outputs:
            root = fg.resolve_buffer_root(g, out)
            check.that(root in by_name, f"kernel output root {root!r} missing from liveness")
            iv = by_name[root]
            check.that(
                iv.birth <= step <= iv.death,
                f"output root {root!r} [{iv.birth}, {iv.death}] not live at step {step}",
            )

    # Every non-weight, non-const graph output root must stay live until num_steps
    for out in plan.outputs:
        root = fg.resolve_buffer_root(g, out)
        nd = g.nodes[root]
        if nd.attrs.get("is_weight", False) or nd.op == "const":
            continue
        check.that(root in by_name, f"output root {root!r} missing from liveness")
        check.equal(
            by_name[root].death,
            num_steps,
            label=f"graph output root {root!r} stays live through exit step {num_steps}",
        )


def _sweep_peak(intervals) -> int:
    """Independent sweep-line peak live bytes calculator."""
    events: list[tuple[int, int]] = []
    for iv in intervals:
        events.append((iv.birth, iv.nbytes))
        events.append((iv.death + 1, -iv.nbytes))
    events.sort(key=lambda e: (e[0], e[1]))
    cur = 0
    peak = 0
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:
            cur += events[i][1]
            i += 1
        peak = max(peak, cur)
    return peak


@case(
    "worked example: 3-matmul chain with reshaped output view alias",
    public=True,
)
def worked_example(ctx):
    # Catches includes_weights, no_view_aliasing, drops_output_extension,
    # half_open_peak_bytes, and wrong_interval_sort
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("m1", "matmul", ("x", "w"))
    g.add_node("v_out", "reshape", ("m1",), {"shape": (16,)})
    g.add_node("m2", "matmul", ("m1", "w"))
    g.add_node("m3", "matmul", ("m2", "w"))
    g.set_outputs(["m3", "v_out"])

    plan = fg.build_fused_plan(g)
    orig_knames = [k.name for k in plan.kernels]
    orig_outs = list(plan.outputs)

    ivs = fg.compute_liveness(plan)
    check.equal([k.name for k in plan.kernels], orig_knames, label="plan.kernels not mutated")
    check.equal(plan.outputs, orig_outs, label="plan.outputs not mutated")

    expected = [
        fg.LiveInterval(name="m1", birth=0, death=3, nbytes=64, root="m1"),
        fg.LiveInterval(name="x", birth=0, death=0, nbytes=64, root="x"),
        fg.LiveInterval(name="m2", birth=1, death=2, nbytes=64, root="m2"),
        fg.LiveInterval(name="m3", birth=2, death=3, nbytes=64, root="m3"),
    ]
    check.equal(ivs, expected, label="worked example liveness intervals")
    check.equal(fg.peak_live_bytes(ivs), 192, label="worked example peak live bytes")
    _check_liveness_invariants(fg, plan, ivs)


@case(
    "resolve_buffer_root follows raw VIEW_OPS chains, folded view_root attrs, and stops at contiguous",
    public=True,
)
def resolve_root_chains(ctx):
    # Catches no_view_aliasing
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 3, 4))
    g.add_node("p", "permute", ("x",), {"dims": (0, 2, 1)})
    g.add_node("s", "slice", ("p",), {"starts": (0, 0, 0), "stops": (2, 4, 1), "steps": (1, 1, 1)})
    g.add_node("e", "expand", ("s",), {"shape": (2, 4, 3)})
    g.add_node("c", "contiguous", ("e",))
    g.add_node("r", "reshape", ("c",), {"shape": (2, 12)})
    g.set_outputs(["r"])
    fg.infer_types(g)

    # Raw unfolded graph (no attrs["view_root"])
    check.equal(fg.resolve_buffer_root(g, "x"), "x", label="root of input")
    check.equal(fg.resolve_buffer_root(g, "p"), "x", label="root of permute")
    check.equal(fg.resolve_buffer_root(g, "s"), "x", label="root of slice(permute)")
    check.equal(fg.resolve_buffer_root(g, "e"), "x", label="root of expand(slice(permute))")
    check.equal(fg.resolve_buffer_root(g, "c"), "c", label="contiguous breaks view chain")
    check.equal(fg.resolve_buffer_root(g, "r"), "c", label="reshape after contiguous roots at c")

    # View-folded graph (uses attrs["view_root"])
    gf = fg.fold_views(g)
    check.equal(fg.resolve_buffer_root(gf, "e"), "x", label="folded view_root of expand")
    check.equal(fg.resolve_buffer_root(gf, "r"), "c", label="folded view_root after contiguous")


@case(
    "peak_live_bytes handles empty input, single-step intervals, and closed endpoint overlap",
    public=True,
)
def peak_live_bytes_closed_and_empty(ctx):
    # Catches half_open_peak_bytes
    fg = ctx.solution
    check.equal(fg.peak_live_bytes([]), 0, label="empty intervals peak is 0")

    single = [fg.LiveInterval("a", birth=2, death=2, nbytes=128, root="a")]
    check.equal(fg.peak_live_bytes(single), 128, label="single-step [2, 2] counts at step 2")

    touching = [
        fg.LiveInterval("a", birth=0, death=1, nbytes=256, root="a"),
        fg.LiveInterval("b", birth=1, death=2, nbytes=512, root="b"),
        fg.LiveInterval("c", birth=2, death=3, nbytes=128, root="c"),
    ]
    # At step 1, both a (256) and b (512) are live -> 768
    check.equal(fg.peak_live_bytes(touching), 768, label="touching closed intervals overlap at step 1")


@case(
    "view aliases inside kernel.inputs and plan.outputs extend root lifetimes",
    public=True,
)
def view_alias_in_kernel_inputs_and_outputs(ctx):
    # Catches no_view_aliasing and drops_output_extension
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_node("a", "relu", ("x",))
    g.add_node("va", "reshape", ("a",), {"shape": (16,)})
    g.add_node("b", "neg", ("x",))
    g.add_node("c", "add", ("va", "va"))
    g.add_node("vx", "reshape", ("x",), {"shape": (16,)})
    g.set_outputs(["c", "vx"])
    fg.infer_types(g)

    # Manually construct a KernelPlan where kernel 2 explicitly references view node "va"
    k0 = fg.FusedKernel("k0", "elementwise", ("a",), ("x",), ("a",), (4, 4))
    k1 = fg.FusedKernel("k1", "elementwise", ("b",), ("x",), ("b",), (4, 4))
    k2 = fg.FusedKernel("k2", "elementwise", ("c",), ("va",), ("c",), (16,))
    plan = fg.KernelPlan(graph=g, kernels=[k0, k1, k2], outputs=["c", "vx"])

    ivs = fg.compute_liveness(plan)
    by_name = {iv.name: iv for iv in ivs}
    check.equal(set(by_name.keys()), {"x", "a", "b", "c"}, label="no separate intervals for views")
    check.equal((by_name["a"].birth, by_name["a"].death), (0, 2), label="va extends a to step 2")
    check.equal((by_name["b"].birth, by_name["b"].death), (1, 1), label="unused output b dies at birth")
    check.equal((by_name["x"].birth, by_name["x"].death), (0, 3), label="vx extends x through exit 3")
    check.equal((by_name["c"].birth, by_name["c"].death), (2, 3), label="c stays live through exit 3")
    check.equal(fg.peak_live_bytes(ivs), 192, label="peak live bytes across steps")
    _check_liveness_invariants(fg, plan, ivs)


@case("weights, views of weights, and const nodes are excluded from liveness")
def excludes_weights_and_consts(ctx):
    # Catches includes_weights and skips_const_exclusion
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 4))
    g.add_input("unused_in", (2, 4))
    g.add_input("w", (2, 4), is_weight=True)
    g.add_const("c", np.ones((2, 4), dtype=np.float32))
    g.add_node("vw", "reshape", ("w",), {"shape": (8,)})
    g.add_node("vc", "reshape", ("c",), {"shape": (8,)})
    g.add_node("y", "add", ("x", "w"))
    g.add_node("z", "add", ("y", "c"))
    g.set_outputs(["z", "w", "vw", "c", "vc"])
    fg.infer_types(g)

    k0 = fg.FusedKernel("k0", "elementwise", ("y",), ("x", "w"), ("y",), (2, 4), weight_inputs=frozenset({"w"}))
    k1 = fg.FusedKernel("k1", "elementwise", ("z",), ("y", "c", "vw"), ("z",), (2, 4))
    plan = fg.KernelPlan(graph=g, kernels=[k0, k1], outputs=["z", "w", "vw", "c", "vc"])

    ivs = fg.compute_liveness(plan)
    by_name = {iv.name: iv for iv in ivs}
    check.equal(
        set(by_name.keys()),
        {"x", "unused_in", "y", "z"},
        label="only runtime activation buffers tracked",
    )
    check.equal((by_name["unused_in"].birth, by_name["unused_in"].death), (0, 0), label="unused input [0, 0]")
    check.equal((by_name["x"].birth, by_name["x"].death), (0, 0), label="x dies at step 0")
    check.equal((by_name["y"].birth, by_name["y"].death), (0, 1), label="y lives [0, 1]")
    check.equal((by_name["z"].birth, by_name["z"].death), (1, 2), label="z lives [1, 2]")
    _check_liveness_invariants(fg, plan, ivs)


@case("empty kernel plan with pure view pass-through keeps runtime input at [0, 0]")
def empty_plan_and_passthrough(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 5))
    g.add_node("v", "reshape", ("x",), {"shape": (15,)})
    g.set_outputs(["v"])

    plan = fg.build_fused_plan(g)
    check.equal(len(plan.kernels), 0, label="pure view plan has 0 kernels")
    ivs = fg.compute_liveness(plan)
    check.equal(
        ivs,
        [fg.LiveInterval(name="x", birth=0, death=0, nbytes=60, root="x")],
        label="pass-through view liveness",
    )
    check.equal(fg.peak_live_bytes(ivs), 60, label="pass-through peak bytes")
    _check_liveness_invariants(fg, plan, ivs)


@case("intervals are sorted by (birth, name) on multi-branch graphs")
def sorting_and_multi_branch_dag(ctx):
    # Catches wrong_interval_sort and drops_output_extension
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("z_in", (2, 4))
    g.add_input("a_in", (2, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("m_b", "matmul", ("z_in", "w"))
    g.add_node("m_a", "matmul", ("a_in", "w"))
    g.add_node("sum_out", "add", ("m_b", "m_a"))
    g.set_outputs(["sum_out", "m_b"])

    plan = fg.build_fused_plan(g)
    ivs = fg.compute_liveness(plan)
    _check_liveness_invariants(fg, plan, ivs)

    exp_ivs = ctx.expected("compute_liveness", plan)
    check.equal(
        [(iv.name, iv.birth, iv.death, iv.nbytes, iv.root) for iv in ivs],
        [(iv.name, iv.birth, iv.death, iv.nbytes, iv.root) for iv in exp_ivs],
        label="intervals match oracle",
    )
    check.equal(fg.peak_live_bytes(ivs), _sweep_peak(ivs), label="peak matches sweep-line")


@case("property: liveness invariants and exact peak bytes hold on random fused DAGs")
def property_random_dags(ctx):
    fg = ctx.solution

    def prop(rng):
        n_rows = int(rng.integers(2, 6))
        d = int(rng.integers(2, 6))
        g = fg.Graph()
        g.add_input("x0", (n_rows, d))
        g.add_input("x1", (n_rows, d))
        g.add_input("w0", (d, d), is_weight=True)
        g.add_input("w1", (d, d), is_weight=True)

        avail = ["x0", "x1"]
        views = []
        n_ops = int(rng.integers(4, 9))
        for i in range(n_ops):
            kind = int(rng.integers(0, 4))
            src = avail[int(rng.integers(0, len(avail)))]
            name = f"n{i}"
            if kind == 0:
                w = "w0" if i % 2 == 0 else "w1"
                g.add_node(name, "matmul", (src, w))
                avail.append(name)
            elif kind == 1:
                op = ["relu", "silu", "neg"][int(rng.integers(0, 3))]
                g.add_node(name, op, (src,))
                avail.append(name)
            elif kind == 2:
                src2 = avail[int(rng.integers(0, len(avail)))]
                g.add_node(name, "add", (src, src2))
                avail.append(name)
            else:
                g.add_node(name, "reshape", (src,), {"shape": (n_rows * d,)})
                views.append(name)

        outs = [avail[-1]]
        if views and rng.random() < 0.6:
            outs.append(views[int(rng.integers(0, len(views)))])
        if len(avail) >= 3 and rng.random() < 0.5:
            outs.append(avail[int(rng.integers(0, len(avail) - 1))])
        g.set_outputs(list(dict.fromkeys(outs)))

        plan = fg.build_fused_plan(g)
        ivs = fg.compute_liveness(plan)
        _check_liveness_invariants(fg, plan, ivs)
        check.equal(fg.peak_live_bytes(ivs), _sweep_peak(ivs), label="peak equals sweep-line")

        exp_ivs = ctx.expected("compute_liveness", plan)
        check.equal(
            [(iv.name, iv.birth, iv.death, iv.nbytes, iv.root) for iv in ivs],
            [(iv.name, iv.birth, iv.death, iv.nbytes, iv.root) for iv in exp_ivs],
            label="random DAG intervals match oracle",
        )

    check.forall(prop, trials=15)
