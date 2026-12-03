# BUG: check_partition_acyclic checks each cluster for convexity independently instead of building the quotient graph, missing multi-cluster cycles.
# ruff: noqa: F821


def check_partition_acyclic(graph: Graph, clusters: list[set[str]]) -> bool:
    rmap = ReachabilityMap.from_graph(graph)
    for cl in clusters:
        if not can_fuse_clusters(graph, cl, set(), rmap):
            return False
    return True
