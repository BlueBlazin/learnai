"""Tests for forge-fusion-legality, a lesson of the chain `forge`."""

from collections import deque

import numpy as np

from learnai.judge import case, check


def _build_diamond_graph(fg):
    g = fg.Graph()
    g.add_input("x", (4, 4))
    g.add_input("w", (4, 4), is_weight=True)
    g.add_node("p", "relu", ("x",))
    g.add_node("m", "matmul", ("p", "w"))
    g.add_node("c", "add", ("p", "m"))
    g.add_node("sib", "exp", ("p",))
    g.set_outputs(["c", "sib"])
    return g


def _bfs_reachable(g, src: str) -> set[str]:
    users: dict[str, list[str]] = {n: [] for n in g.nodes}
    for name, node in g.nodes.items():
        for inp in node.inputs:
            users[inp].append(name)
    seen: set[str] = set()
    q = deque(users[src])
    while q:
        cur = q.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in users[cur]:
            if nxt not in seen:
                q.append(nxt)
    return seen


def _random_dag(fg, rng: np.random.Generator, n_compute: int = 10):
    g = fg.Graph()
    g.add_input("x0", (4, 4))
    g.add_input("x1", (4, 4))
    names = ["x0", "x1"]
    for i in range(n_compute):
        name = f"n{i}"
        if rng.random() < 0.45:
            inp = names[int(rng.integers(0, len(names)))]
            g.add_node(name, "relu", (inp,))
        else:
            i0 = names[int(rng.integers(0, len(names)))]
            i1 = names[int(rng.integers(0, len(names)))]
            g.add_node(name, "add", (i0, i1))
        names.append(name)
    g.set_outputs([names[-1]])
    return g, names


@case("worked example: diamond cycle rejection, sibling merge, and partition check", public=True)
def worked_example(ctx):
    fg = ctx.solution
    g = _build_diamond_graph(fg)
    rmap = fg.ReachabilityMap.from_graph(g)
    pos = {n: i for i, n in enumerate(rmap.nodes)}
    check.equal(set(rmap.nodes), set(g.nodes.keys()), label="rmap.nodes covers all graph nodes")
    for name, node in g.nodes.items():
        for inp in node.inputs:
            check.that(pos[inp] < pos[name], f"rmap.nodes not topologically ordered: {inp!r} must precede {name!r}")

    check.equal(rmap.is_reachable("p", "c"), True, label="is_reachable(p, c)")
    check.equal(rmap.is_reachable("c", "p"), False, label="is_reachable(c, p)")
    check.equal(rmap.is_reachable("p", "p"), False, label="is_reachable(p, p) must be strict")
    check.equal(rmap.ancestors("c"), frozenset({"x", "w", "p", "m"}), label="ancestors(c)")
    check.equal(rmap.descendants("p"), frozenset({"m", "c", "sib"}), label="descendants(p)")

    a, b = {"p"}, {"c"}
    check.equal(
        fg.can_fuse_clusters(g, a, b, rmap),
        False,
        label="can_fuse_clusters({p}, {c}) on diamond",
    )
    check.equal(a, {"p"}, label="cluster_a not mutated")
    check.equal(b, {"c"}, label="cluster_b not mutated")
    check.equal(
        fg.can_fuse_clusters(g, {"p"}, {"c"}),
        False,
        label="can_fuse_clusters without precomputed reach",
    )
    check.equal(
        fg.can_fuse_clusters(g, {"p"}, {"sib"}, rmap),
        True,
        label="can_fuse_clusters({p}, {sib})",
    )
    check.equal(
        fg.can_fuse_clusters(g, {"p", "m"}, {"c"}, rmap),
        True,
        label="can_fuse_clusters({p, m}, {c}) includes intermediate m",
    )

    part_bad = [{"p", "c"}, {"m"}]
    part_good = [{"p", "sib"}, {"m", "c"}]
    check.equal(
        fg.check_partition_acyclic(g, part_bad),
        False,
        label="check_partition_acyclic on cyclic partition",
    )
    check.equal(
        fg.check_partition_acyclic(g, part_good),
        True,
        label="check_partition_acyclic on acyclic partition",
    )
    check.equal(part_bad, [{"p", "c"}, {"m"}], label="clusters list not mutated")


@case("strict reachability: self-reachability and unknown nodes return False", public=True)
def strict_reachability_and_unknown_nodes(ctx):
    # Catches self_reachable
    fg = ctx.solution
    g = _build_diamond_graph(fg)
    rmap = fg.ReachabilityMap.from_graph(g)

    for n in g.nodes:
        check.equal(
            rmap.is_reachable(n, n),
            False,
            label=f"strict self-reachability for {n!r}",
        )
        check.that(n not in rmap.ancestors(n), f"{n!r} must not be in its own ancestors")
        check.that(n not in rmap.descendants(n), f"{n!r} must not be in its own descendants")

    check.equal(rmap.is_reachable("missing", "p"), False, label="unknown src")
    check.equal(rmap.is_reachable("p", "missing"), False, label="unknown dst")
    check.equal(rmap.is_reachable("missing", "missing"), False, label="unknown both")


@case("multi-hop transitive paths, reversed cluster order, and internal union nodes", public=True)
def multihop_symmetry_and_union(ctx):
    # Catches direct_edges_only, asymmetric_can_fuse, forgets_subtract_union
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 2))
    g.add_node("a", "relu", ("x",))
    g.add_node("b", "exp", ("a",))
    g.add_node("c", "tanh", ("b",))
    g.add_node("d", "add", ("a", "c"))
    g.set_outputs(["d"])

    rmap = fg.ReachabilityMap.from_graph(g)
    check.equal(rmap.is_reachable("x", "d"), True, label="4-hop reachability x -> d")
    check.equal(rmap.is_reachable("a", "d"), True, label="3-hop reachability a -> d")
    check.equal(rmap.is_reachable("a", "c"), True, label="2-hop reachability a -> c")

    # Illegal in both argument orders because b (and c) sit outside the union
    check.equal(fg.can_fuse_clusters(g, {"a"}, {"c"}, rmap), False, label="can_fuse({a}, {c})")
    check.equal(fg.can_fuse_clusters(g, {"c"}, {"a"}, rmap), False, label="can_fuse({c}, {a}) reversed")
    check.equal(fg.can_fuse_clusters(g, {"d"}, {"a"}, rmap), False, label="can_fuse({d}, {a}) reversed")

    # Legal when intermediate nodes are inside the union
    check.equal(
        fg.can_fuse_clusters(g, {"a", "b"}, {"c"}, rmap),
        True,
        label="can_fuse({a, b}, {c}) with internal node b",
    )
    check.equal(
        fg.can_fuse_clusters(g, {"c"}, {"a", "b"}, rmap),
        True,
        label="can_fuse({c}, {a, b}) reversed",
    )
    check.equal(
        fg.can_fuse_clusters(g, {"a", "b", "c"}, {"d"}, rmap),
        True,
        label="can_fuse({a, b, c}, {d})",
    )


@case("quotient cycles across two convex clusters and unlisted singleton nodes", public=True)
def quotient_cycles_and_unlisted_singletons(ctx):
    # Catches partition_ignores_multi_cluster_cycle and partition_drops_unlisted_nodes
    fg = ctx.solution
    g_diam = _build_diamond_graph(fg)
    # m is unlisted, so it must be treated as an implicit singleton creating {p, c} -> m -> {p, c}
    check.equal(
        fg.check_partition_acyclic(g_diam, [{"p", "c"}]),
        False,
        label="unlisted singleton m closes cycle with {p, c}",
    )

    # Two independent chains: a1 -> b1 and b2 -> a2.
    # Each cluster {a1, a2} and {b1, b2} is individually convex, yet contracting both forms a 2-cycle.
    g_par = fg.Graph()
    g_par.add_input("x", (2, 2))
    g_par.add_input("y", (2, 2))
    g_par.add_node("a1", "relu", ("x",))
    g_par.add_node("b1", "exp", ("a1",))
    g_par.add_node("b2", "tanh", ("y",))
    g_par.add_node("a2", "neg", ("b2",))
    g_par.set_outputs(["b1", "a2"])

    rmap = fg.ReachabilityMap.from_graph(g_par)
    check.equal(fg.can_fuse_clusters(g_par, {"a1"}, {"a2"}, rmap), True, label="{a1, a2} alone is legal")
    check.equal(fg.can_fuse_clusters(g_par, {"b1"}, {"b2"}, rmap), True, label="{b1, b2} alone is legal")
    check.equal(
        fg.check_partition_acyclic(g_par, [{"a1", "a2"}, {"b1", "b2"}]),
        False,
        label="two individually convex clusters forming a 2-cycle",
    )


@case("parallel inter-cluster edges, empty partition, and full-graph cluster")
def parallel_edges_and_boundary_partitions(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (3, 3))
    g.add_node("u1", "relu", ("x",))
    g.add_node("u2", "neg", ("x",))
    # Two distinct edges from cluster {u1, u2} into cluster {v1, v2}
    g.add_node("v1", "add", ("u1", "u2"))
    g.add_node("v2", "mul", ("u1", "v1"))
    g.set_outputs(["v2"])

    check.equal(fg.check_partition_acyclic(g, []), True, label="empty cluster list is acyclic")
    check.equal(
        fg.check_partition_acyclic(g, [{"u1", "u2"}, {"v1", "v2"}]),
        True,
        label="parallel inter-cluster edges deduplicated in topological check",
    )
    check.equal(
        fg.check_partition_acyclic(g, [set(g.nodes.keys())]),
        True,
        label="single cluster containing all nodes is acyclic",
    )
    # Multi-hop cycle through 3 clusters: C0 -> C1 -> C2 -> C0
    g3 = fg.Graph()
    g3.add_input("x", (2, 2))
    g3.add_node("p0", "relu", ("x",))
    g3.add_node("q0", "exp", ("p0",))
    g3.add_node("q1", "tanh", ("x",))
    g3.add_node("r0", "neg", ("q1",))
    g3.add_node("r1", "silu", ("x",))
    g3.add_node("p1", "relu", ("r1",))
    g3.set_outputs(["q0", "r0", "p1"])
    check.equal(
        fg.check_partition_acyclic(g3, [{"p0", "p1"}, {"q0", "q1"}, {"r0", "r1"}]),
        False,
        label="3-cluster cycle C0 -> C1 -> C2 -> C0",
    )


@case("asymmetric multi-node bypasses and overlapping cluster inputs")
def asymmetric_bypass_and_overlap(ctx):
    fg = ctx.solution
    g = fg.Graph()
    g.add_input("x", (2, 2))
    g.add_node("n1", "relu", ("x",))
    g.add_node("n2", "exp", ("n1",))
    g.add_node("n3", "tanh", ("n2",))
    g.add_node("n4", "neg", ("n1",))
    g.add_node("n5", "add", ("n3", "n4"))
    g.set_outputs(["n5"])

    rmap = fg.ReachabilityMap.from_graph(g)
    # n1 -> n4 -> n5 bypasses {n1, n2, n3, n5} via external node n4
    check.equal(
        fg.can_fuse_clusters(g, {"n5"}, {"n1", "n2", "n3"}, rmap),
        False,
        label="external bypass n4 blocks merge",
    )
    # Including n4 makes it legal
    check.equal(
        fg.can_fuse_clusters(g, {"n5", "n4"}, {"n1", "n2", "n3"}, rmap),
        True,
        label="including bypass n4 makes merge legal",
    )
    # Overlapping clusters with internal intermediate node
    check.equal(
        fg.can_fuse_clusters(g, {"n1", "n2"}, {"n2", "n3"}, rmap),
        True,
        label="overlapping chain clusters are legal",
    )


@case("property: ReachabilityMap matches independent BFS on random DAGs")
def property_reachability_matches_bfs(ctx):
    fg = ctx.solution

    def prop(rng):
        g, names = _random_dag(fg, rng, n_compute=int(rng.integers(6, 14)))
        rmap = fg.ReachabilityMap.from_graph(g)
        check.equal(set(rmap.nodes), set(names), label="ReachabilityMap.nodes covers graph")
        pos = {n: i for i, n in enumerate(rmap.nodes)}
        for name, node in g.nodes.items():
            for inp in node.inputs:
                check.that(pos[inp] < pos[name], f"rmap.nodes not topologically ordered: {inp!r} before {name!r}")
        for u in names:
            expected_desc = frozenset(_bfs_reachable(g, u))
            check.equal(rmap.descendants(u), expected_desc, label=f"descendants({u!r})")
            for v in names:
                exp = v in expected_desc
                check.equal(rmap.is_reachable(u, v), exp, label=f"is_reachable({u!r}, {v!r})")
                check.equal(u in rmap.ancestors(v), exp, label=f"{u!r} in ancestors({v!r})")

    check.forall(prop, trials=12)


@case("property: can_fuse_clusters(A, B) equals check_partition_acyclic([A | B]) on random DAGs")
def property_can_fuse_equals_quotient_acyclicity(ctx):
    fg = ctx.solution

    def prop(rng):
        g, names = _random_dag(fg, rng, n_compute=int(rng.integers(6, 13)))
        rmap = fg.ReachabilityMap.from_graph(g)
        for _ in range(10):
            perm = list(rng.permutation(names))
            sz_a = int(rng.integers(1, 4))
            sz_b = int(rng.integers(1, 4))
            ca = set(perm[:sz_a])
            cb = set(perm[sz_a : sz_a + sz_b])
            ab = fg.can_fuse_clusters(g, ca, cb, rmap)
            ba = fg.can_fuse_clusters(g, cb, ca, rmap)
            quot = fg.check_partition_acyclic(g, [ca | cb])
            check.equal(ab, ba, label="can_fuse_clusters must be symmetric")
            check.equal(ab, quot, label="can_fuse_clusters must match quotient acyclicity of [A | B]")

    check.forall(prop, trials=12)
