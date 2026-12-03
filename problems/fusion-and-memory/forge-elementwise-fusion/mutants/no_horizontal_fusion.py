# BUG: fuse_elementwise performs vertical fusion only and skips horizontal sibling multi-output fusion.
# ruff: noqa: F821


def fuse_elementwise(graph: Graph) -> KernelPlan:
    g = _materialize_view_outputs(fold_views(graph))
    order = g.topo_sort()
    clusters: list[set[str]] = []
    kinds: list[str] = []
    shapes: list[tuple[int, ...]] = []

    for name in order:
        node = g.nodes[name]
        if node.op in ("input", "const") or node.op in VIEW_OPS:
            continue
        assert node.type is not None
        clusters.append({name})
        if node.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif node.op in REDUCE_OPS:
            kinds.append("reduction")
        elif node.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")
        shapes.append(node.type.shape)

    changed = True
    while changed:
        changed = False
        node_to_cid = {n: i for i, cl in enumerate(clusters) for n in cl}
        for ci in range(len(clusters)):
            if kinds[ci] != "elementwise":
                continue
            for n in list(clusters[ci]):
                for inp in g.nodes[n].inputs:
                    root, _ = _resolve_operand_view(g, inp)
                    pi = node_to_cid.get(root)
                    if pi is None or pi == ci:
                        continue
                    if kinds[pi] != "elementwise" or shapes[pi] != shapes[ci]:
                        continue
                    merged = clusters[pi] | clusters[ci]
                    trial = [
                        merged if k == min(pi, ci) else cl
                        for k, cl in enumerate(clusters)
                        if k != max(pi, ci)
                    ]
                    if check_partition_acyclic(g, trial):
                        lo, hi = min(pi, ci), max(pi, ci)
                        clusters[lo] = merged
                        del clusters[hi]
                        del kinds[hi]
                        del shapes[hi]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)
