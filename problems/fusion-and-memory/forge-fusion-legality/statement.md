After this lesson, `forge` can precompute transitive reachability over any SSA graph and verify whether merging two operator clusters or contracting an entire cluster partition keeps the execution graph acyclic. This lesson builds the legality foundation of the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `GraphError`, `Graph.topo_sort()`, and `Graph.nodes` from `compiler-ir`, plus the given `ReachabilityMap` class skeleton for this lesson:

- `ReachabilityMap(nodes, ancestors_map, descendants_map)`: stores `self.nodes` (a `list[str]`), `self._ancestors` (`dict[str, frozenset[str]]`), and `self._descendants` (`dict[str, frozenset[str]]`).
- `ReachabilityMap.ancestors(node)`: returns the `frozenset[str]` of strict ancestors that can reach `node` (empty `frozenset` if `node` is unknown).
- `ReachabilityMap.descendants(node)`: returns the `frozenset[str]` of strict descendants reachable from `node` (empty `frozenset` if `node` is unknown).

Search the file for `# ---- Lesson 90: forge-fusion-legality` to find the section banner and your four stubs (`ReachabilityMap.from_graph`, `ReachabilityMap.is_reachable`, `can_fuse_clusters`, and `check_partition_acyclic`).

## Mental model

Fusing a set of SSA nodes $U$ into one kernel replaces every node in $U$ with a single atomic node in the execution graph. Every incoming edge to $U$ must finish before $U$ starts, and every outgoing edge from $U$ waits until $U$ completes.

Suppose two clusters $A$ and $B$ merge into $U = A \cup B$, and some external node $X \notin U$ lies on a directed path $u \to^+ X \to^+ v$ with $u, v \in U$. Contracting $U$ turns $u \to^+ X$ into $U \to^+ X$ and $X \to^+ v$ into $X \to^+ U$, creating a cycle $U \to^+ X \to^+ U$. Neither $U$ nor $X$ can execute first.

| graph pattern | candidate merge $U$ | external node $X \notin U$ between $U$ and $U$? | legal? |
|---|---|---|---|
| direct edge `p -> sib` | `{"p", "sib"}` | none | yes |
| siblings `x -> a`, `x -> b` | `{"a", "b"}` | none | yes |
| diamond `p -> m -> c` and `p -> c` | `{"p", "c"}` | yes (`m`) | no |
| diamond `p -> m -> c` and `p -> c` | `{"p", "m", "c"}` | none (`m` is inside $U$) | yes |

Pairwise convexity (`can_fuse_clusters`) guarantees that contracting a single merged cluster $U$ against singleton external nodes stays acyclic. When a partition already holds multiple multi-node clusters, two individually convex clusters can still form a multi-cluster cycle. For example, two disjoint edges `a1 -> b1` and `b2 -> a2` allow `{"a1", "a2"}` and `{"b1", "b2"}` individually, yet the partition `[{"a1", "a2"}, {"b1", "b2"}]` creates a 2-cycle between the two clusters. Checking the full contracted quotient graph catches those cycles.

> [!CHECK In a graph with edges `p -> a -> b -> c` and `p -> c`, can `{"p", "a"}` fuse with `{"b"}`? Can `{"p", "a"}` fuse with `{"c"}`?]
> `{"p", "a"}` can fuse with `{"b"}` because every intermediate node on paths inside `{"p", "a", "b"}` is already in the union. `{"p", "a"}` cannot fuse with `{"c"}` because external node `b` lies on the path `a -> b -> c`.

## Specification

```python
class ReachabilityMap:
    @classmethod
    def from_graph(cls, graph: Graph) -> ReachabilityMap: ...

    def is_reachable(self, src: str, dst: str) -> bool: ...

def can_fuse_clusters(
    graph: Graph,
    cluster_a: set[str],
    cluster_b: set[str],
    reach: ReachabilityMap | None = None,
) -> bool: ...

def check_partition_acyclic(graph: Graph, clusters: list[set[str]]) -> bool: ...
```

### `ReachabilityMap.from_graph(cls, graph)`

- Computes strict transitive closure over `graph` (a validated SSA DAG).
- For every node `n` in `graph`, `ancestors(n)` contains every node `a` with a non-empty directed path `a ->+ n`, and `descendants(n)` contains every node `d` with a non-empty directed path `n ->+ d`.
- A node is never in its own `ancestors(n)` or `descendants(n)`.
- Returns an instance `cls(order, ancestors_map, descendants_map)` where `order` is a topological ordering of `graph` and map values are `frozenset[str]`.

### `ReachabilityMap.is_reachable(self, src, dst)`

- Returns `True` if and only if there is a non-empty directed path from `src` to `dst`.
- Returns `False` when `src == dst`, or when either `src` or `dst` is not in the graph.

### `can_fuse_clusters(graph, cluster_a, cluster_b, reach=None)`

- Uses `reach` when provided; otherwise computes `ReachabilityMap.from_graph(graph)`.
- Let $U = \text{cluster\_a} \cup \text{cluster\_b}$.
- Returns `True` if and only if no node $X \notin U$ is simultaneously a strict descendant of some node in $U$ and a strict ancestor of some node in $U$.
- Symmetric in `cluster_a` and `cluster_b`: `can_fuse_clusters(g, A, B)` equals `can_fuse_clusters(g, B, A)`.

### `check_partition_acyclic(graph, clusters)`

- `clusters` is a list of disjoint subsets of `graph.nodes`. Any node in `graph.nodes` not listed in `clusters` is treated as its own singleton cluster.
- Builds the contracted quotient graph whose vertices are the clusters (listed plus implicit singletons) and whose directed edges `(src_cid, dst_cid)` come from every graph data edge `inp -> name` with `src_cid != dst_cid` (ignoring internal edges inside a cluster and deduplicating parallel edges between the same pair of clusters).
- Returns `True` if and only if the quotient graph has no directed cycle (every cluster vertex can be topologically ordered). An empty `clusters` list returns `True` on any DAG.

## Example

Consider the graph with inputs `x`, `w` and compute nodes `p = relu(x)`, `m = matmul(p, w)`, `c = add(p, m)`, and `sib = exp(p)` (outputs `["c", "sib"]`):

- `rmap = ReachabilityMap.from_graph(g)` produces:
  - `rmap.is_reachable("p", "c") == True`, `rmap.is_reachable("c", "p") == False`, `rmap.is_reachable("p", "p") == False`.
  - `rmap.ancestors("c") == frozenset({"x", "w", "p", "m"})`.
  - `rmap.descendants("p") == frozenset({"m", "c", "sib"})`.
- `can_fuse_clusters(g, {"p"}, {"c"}, rmap)` returns `False` because `m` lies outside `{"p", "c"}` on `p -> m -> c`.
- `can_fuse_clusters(g, {"p"}, {"sib"}, rmap)` returns `True` (no external path between `p` and `sib`).
- `can_fuse_clusters(g, {"p", "m"}, {"c"}, rmap)` returns `True` (`m` is inside the union).
- `check_partition_acyclic(g, [{"p", "c"}, {"m"}])` returns `False`.
- `check_partition_acyclic(g, [{"p", "sib"}, {"m", "c"}])` returns `True`.

## Constraints

- None of the functions may mutate `graph`, `cluster_a`, `cluster_b`, or `clusters`.
- All boolean and set outputs are checked for exact equality.
- Property tests verify `ReachabilityMap` against independent graph traversal and verify `can_fuse_clusters(g, A, B) == check_partition_acyclic(g, [A | B])` across random DAGs.

## Why this matters

Every fusion pass in a tensor compiler risks turning an acyclic computation into a deadlocked schedule when a fused producer still feeds an unfused op whose output later rejoins the consumer. OpenXLA maintains a bitset `HloReachabilityMap` (`xla/hlo/analysis/hlo_reachability.h`) so `InstructionFusion` (`xla/service/instruction_fusion.cc`) can reject cyclic merges in microseconds, and TorchInductor runs `Scheduler.will_fusion_create_cycle` (`torch/_inductor/scheduler.py`) before committing any node merge.
