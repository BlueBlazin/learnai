# BUG: _node_save_cost assigns finite byte cost to VIEW_OPS instead of math.inf, allowing zero-copy views to be saved instead of recomputed.
# ruff: noqa: F821


def _node_save_cost(node: Node) -> float:
    if node.op == "input" and node.attrs.get("is_weight", False):
        return 0.0
    if node.op == "const":
        return 0.0
    if node.type is None:
        return math.inf
    return float(node.type.nbytes)
