# BUG: build_eager_plan omits _materialize_view_outputs, failing when a graph output is a zero-copy view.
# ruff: noqa: F821


def build_eager_plan(graph):
    g = fold_views(graph)
    clusters = []
    kinds = []
    for name in g.topo_sort():
        nd = g.nodes[name]
        if nd.op in ("input", "const") or nd.op in VIEW_OPS:
            continue
        clusters.append({name})
        if nd.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif nd.op in REDUCE_OPS:
            kinds.append("reduction")
        elif nd.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")
    return _plan_from_clusters(g, clusters, kinds)
