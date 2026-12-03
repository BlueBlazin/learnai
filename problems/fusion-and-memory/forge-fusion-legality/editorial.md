## The idea

Contracting a subset of nodes $U$ in a DAG into one atomic fused kernel is legal if and only if $U$ is **convex**: no external node $X \notin U$ lies on a directed path $u \to^+ X \to^+ v$ with $u, v \in U$.

1. **Strict transitive closure (`ReachabilityMap`).** Walking `graph.topo_sort()` forward propagates strict ancestors in one pass: `anc[n]` receives each direct input `inp` plus `anc[inp]`. Inverting `anc` populates `desc[a]` with every `n` whose ancestors contain `a`. Because `graph` is a DAG, no node ever enters its own ancestor or descendant set, so `is_reachable(src, dst)` is `dst in self._descendants.get(src, frozenset())`.
2. **Pairwise cluster convexity (`can_fuse_clusters`).** Given `union = set(cluster_a) | set(cluster_b)`, collect `reach_from_u` (the union of `descendants(u)` for `u in union`) and `reach_to_u` (the union of `ancestors(u)` for `u in union`). Any node in `(reach_from_u & reach_to_u) - union` is an external witness `X` with `u ->+ X ->+ v`. Subtracting `union` ensures nodes already inside `cluster_a` or `cluster_b` do not trigger false rejections, and computing over `union` makes the test symmetric in `cluster_a` and `cluster_b`.
3. **Full quotient acyclicity (`check_partition_acyclic`).** Checking convexity per cluster is not enough once multiple clusters exist: two individually convex clusters can still form a multi-cluster cycle (for instance `a1 -> b1` and `b2 -> a2` with clusters `{"a1", "a2"}` and `{"b1", "b2"}`). Assigning every listed cluster a unique id, assigning every unlisted node a singleton id, adding deduplicated inter-cluster edges (`src != dst`), and running Kahn's topological sort decides acyclicity for the entire partition.

## Reference solution (Python)

```python
class ReachabilityMap:
    @classmethod
    def from_graph(cls, graph: Graph) -> ReachabilityMap:
        order = graph.topo_sort()
        anc: dict[str, set[str]] = {n: set() for n in order}
        for n in order:
            for inp in graph.nodes[n].inputs:
                anc[n].add(inp)
                anc[n].update(anc[inp])
        desc: dict[str, set[str]] = {n: set() for n in order}
        for n in reversed(order):
            for a in anc[n]:
                desc[a].add(n)
        return cls(
            order,
            {k: frozenset(v) for k, v in anc.items()},
            {k: frozenset(v) for k, v in desc.items()},
        )

    def is_reachable(self, src: str, dst: str) -> bool:
        return dst in self._descendants.get(src, frozenset())


def can_fuse_clusters(
    graph: Graph,
    cluster_a: set[str],
    cluster_b: set[str],
    reach: ReachabilityMap | None = None,
) -> bool:
    rmap = reach if reach is not None else ReachabilityMap.from_graph(graph)
    union = set(cluster_a) | set(cluster_b)
    reach_from_u: set[str] = set()
    reach_to_u: set[str] = set()
    for u in union:
        reach_from_u.update(rmap.descendants(u))
        reach_to_u.update(rmap.ancestors(u))
    between = (reach_from_u & reach_to_u) - union
    return len(between) == 0
```

`check_partition_acyclic` maps every node in `clusters` to its cluster id and every unlisted node in `graph.nodes` to a new singleton id, adds each distinct edge `(src_cid, dst_cid)` with `src_cid != dst_cid` once to `adj` and `indeg`, and returns `visited == next_cid` after Kahn's BFS queue drains.

## Common mistakes

- **Treating nodes as self-reachable** (`self_reachable`): returning `True` when `src == dst` breaks strict reachability semantics (`u ->+ v` requires at least one edge).
- **Recording only direct edges** (`direct_edges_only`): failing to propagate `anc[inp]` misses multi-hop paths such as `a -> b -> c -> d`, allowing illegal merges across intermediate nodes.
- **Checking only one direction in `can_fuse_clusters`** (`asymmetric_can_fuse`): intersecting `descendants(cluster_a)` with `ancestors(cluster_b)` misses cycles when `cluster_b` feeds `cluster_a` through an external node.
- **Forgetting to subtract `union`** (`forgets_subtract_union`): counting nodes already inside `cluster_a | cluster_b` as witnesses falsely rejects valid merges like `{"p", "m"}` with `{"c"}`.
- **Reducing partition acyclicity to per-cluster convexity** (`partition_ignores_multi_cluster_cycle`): checking `can_fuse_clusters` on each cluster independently misses 2-cycles and k-cycles formed between two or more clusters.
- **Dropping unlisted nodes in `check_partition_acyclic`** (`partition_drops_unlisted_nodes`): omitting nodes not present in `clusters` misses cycles that pass through an unlisted singleton node such as `m` in `p -> m -> c`.

## Complexity

Let $V = |\text{graph.nodes}|$ and $E$ be the number of data edges. `ReachabilityMap.from_graph` takes $O(V(V + E))$ time and $O(V^2)$ space in the worst case. `is_reachable` takes $O(1)$ average time. `can_fuse_clusters` takes $O(|U| \cdot V)$ given a precomputed `ReachabilityMap`. `check_partition_acyclic` takes $O(V + E)$ time and space.

## In the wild

OpenXLA tracks transitive reachability in `xla/hlo/analysis/hlo_reachability.h` (`HloReachabilityMap`, backed by compact bitsets over topological order) and uses it in `xla/service/instruction_fusion.cc` (`CanFuseOnAllPaths`) to reject any fusion that would introduce a cycle through an external HLO instruction. TorchInductor enforces the same rule in `torch/_inductor/scheduler.py` (`Scheduler.will_fusion_create_cycle`), walking fused-node ancestors before committing a merge inside `Scheduler.can_fuse`.

**The same.** Both `forge` and OpenXLA/TorchInductor forbid contracting a cluster whenever an external node lies on a directed path from the cluster back into the cluster, and both allow merging independent siblings (multi-output fusion) when no external path connects them.

**Different.** OpenXLA stores reachability rows as dense machine-word bitsets and updates them incrementally as instructions fuse, and can resolve diamond cycles by duplicating cheap producer ops instead of refusing fusion. `forge` uses Python `frozenset` maps for clarity and keeps producer nodes single-copy until later fusion passes decide what to merge.
