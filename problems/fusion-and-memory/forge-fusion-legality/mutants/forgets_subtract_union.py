# BUG: can_fuse_clusters forgets to subtract union from (reach_from_u & reach_to_u), falsely rejecting merges with internal intermediate nodes.
# ruff: noqa: F821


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
    between = reach_from_u & reach_to_u
    return len(between) == 0
