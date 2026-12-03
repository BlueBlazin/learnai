# BUG: _can_fuse_into_reduction allows row_epilogue without checking inner_size == 1, illegally fusing broadcast epilogues onto non-last-axis reductions.
# ruff: noqa: F821


def _can_fuse_into_reduction(
    graph: Graph,
    red_cluster: set[str],
    cand_cluster: set[str],
    role: str,
) -> bool:
    red_nodes = [n for n in red_cluster if graph.nodes[n].op in REDUCE_OPS]
    if len(red_nodes) != 1:
        return False
    if any(graph.nodes[n].op not in ELEMENTWISE_OPS for n in cand_cluster):
        return False
    red_node = graph.nodes[red_nodes[0]]
    in_node = graph.nodes[red_node.inputs[0]]
    assert in_node.type is not None and red_node.type is not None
    red_in_shape = in_node.type.shape
    red_out_shape = red_node.type.shape
    cand_shapes = {
        graph.nodes[n].type.shape for n in cand_cluster if graph.nodes[n].type is not None
    }
    if len(cand_shapes) != 1:
        return False
    cand_shape = next(iter(cand_shapes))
    if role == "prologue":
        return cand_shape == red_in_shape
    if role == "scalar_epilogue":
        return cand_shape == red_out_shape
    if role == "row_epilogue":
        return cand_shape == red_in_shape
    return False
