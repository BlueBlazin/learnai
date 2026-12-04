# BUG: optimize_graph skips CSE, DCE, and algebraic simplification, leaving redundant and dead ops in the graph.
# ruff: noqa: F821


def optimize_graph(graph, *, assume_finite=False):
    g = infer_types(graph.clone())
    g = fold_views(g)
    return infer_types(g)
