# BUG: simplify_algebra runs only one pass instead of iterating to fixed point, missing cascaded simplifications.
# ruff: noqa: F821


def simplify_algebra(
    graph: Graph,
    *,
    assume_finite: bool = False,
    max_iters: int = 16,
) -> Graph:
    cur = graph.clone()
    if all(cur.nodes[inp].type is not None for inp in cur.inputs):
        cur = infer_types(cur)
    cur = fold_constants(cur)
    cur, _ = _simplify_once(cur, assume_finite=assume_finite)
    cur = eliminate_common_subexpressions(cur)
    if all(cur.nodes[inp].type is not None for inp in cur.inputs):
        cur = infer_types(cur)
    return cur
