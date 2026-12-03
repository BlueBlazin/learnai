# BUG: _node_save_cost charges full nbytes for immutable weights (is_weight=True) instead of 0.0.
# ruff: noqa: F821


def _node_save_cost(node: Node) -> float:
    if node.op == "const":
        return 0.0
    if node.op in VIEW_OPS:
        return math.inf
    if node.type is None:
        return math.inf
    return float(node.type.nbytes)
