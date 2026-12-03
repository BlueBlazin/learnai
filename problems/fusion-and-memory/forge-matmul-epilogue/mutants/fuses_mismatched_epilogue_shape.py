# BUG: _can_fuse_matmul_epilogue omits the output-shape equality check, fusing broadcast-expanded elementwise consumers onto matmul.
# ruff: noqa: F821


def _can_fuse_matmul_epilogue(
    graph: Graph,
    mm_cluster: set[str],
    cand_cluster: set[str],
) -> bool:
    mm_nodes = [n for n in mm_cluster if graph.nodes[n].op == "matmul"]
    if len(mm_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    return any(
        _resolve_operand_view(graph, inp)[0] in mm_cluster
        for n in cand_cluster
        for inp in graph.nodes[n].inputs
        if graph.nodes[inp].op != "const"
    )
