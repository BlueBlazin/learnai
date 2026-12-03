In a DAG, `graph.topo_sort()` visits every producer before its consumers. As you walk nodes in topological order, how can you compute `anc[n]` from `anc[inp]` for each input `inp` of `n` in one pass? Once `anc` is complete, how do you invert it to populate `desc`?

---

For `can_fuse_clusters(graph, cluster_a, cluster_b, reach=None)`, form `union = set(cluster_a) | set(cluster_b)`. Every node reachable *from* `union` is `reach_from_u = union of rmap.descendants(u)` for `u in union`. Every node that can reach *into* `union` is `reach_to_u = union of rmap.ancestors(u)` for `u in union`. What does the set `(reach_from_u & reach_to_u) - union` represent?

---

Any node `x` in `(reach_from_u & reach_to_u) - union` sits strictly outside `union` while lying on a path `u ->+ x ->+ v` for some `u, v in union`, so contracting `union` creates a cycle through `x`. Therefore `can_fuse_clusters` returns `len((reach_from_u & reach_to_u) - union) == 0`.

---

For `check_partition_acyclic(graph, clusters)`, map each node in `clusters[cid]` to cluster id `cid`, and assign every remaining node in `graph.nodes` its own fresh singleton id. Build the deduplicated quotient adjacency list and indegree array across edges where `src_cid != dst_cid`, then run Kahn's algorithm: the quotient graph is acyclic if and only if the number of popped vertices equals the total number of cluster vertices.
