# BUG: can_fuse_clusters only checks paths from cluster_a to cluster_b and misses external paths from cluster_b to cluster_a.
# ruff: noqa: F821


def can_fuse_clusters(
    graph: Graph,
    cluster_a: set[str],
    cluster_b: set[str],
    reach: ReachabilityMap | None = None,
) -> bool:
    rmap = reach if reach is not None else ReachabilityMap.from_graph(graph)
    union = set(cluster_a) | set(cluster_b)
    from_a: set[str] = set()
    to_b: set[str] = set()
    for u in cluster_a:
        from_a.update(rmap.descendants(u))
    for v in cluster_b:
        to_b.update(rmap.ancestors(v))
    between = (from_a & to_b) - union
    return len(between) == 0
