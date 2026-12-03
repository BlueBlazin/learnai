# BUG: estimate_op_flops charges matmul by output numel alone, omitting the 2*K contraction factor.
# ruff: noqa: F821


def estimate_op_flops(node: Node, graph: Graph) -> int:
    if node.op in ("input", "const") or node.op in VIEW_OPS:
        return 0
    assert node.type is not None
    if node.op == "matmul":
        return node.type.numel
    if node.op in REDUCE_OPS:
        in_t = graph.nodes[node.inputs[0]].type
        assert in_t is not None
        return in_t.numel
    if node.op in ("exp", "log", "sqrt", "rsqrt", "silu", "tanh", "pow"):
        return 4 * node.type.numel
    return node.type.numel
