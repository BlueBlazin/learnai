# BUG: fuse_elementwise skips check_partition_acyclic when merging vertical elementwise clusters, creating cycles across unfusible barriers.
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

    def _cluster_inputs(cl: set[str]) -> set[str]:
        res: set[str] = set()
        for n in cl:
            for inp in g.nodes[n].inputs:
                if inp in cl or g.nodes[inp].op == "const":
                    continue
                root, _ = _resolve_operand_view(g, inp)
                res.add(root)
        return res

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
                    lo, hi = min(pi, ci), max(pi, ci)
                    clusters[lo] = clusters[pi] | clusters[ci]
                    del clusters[hi]
                    del kinds[hi]
                    del shapes[hi]
                    changed = True
                    break
                if changed:
                    break
            if changed:
                break

    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            if kinds[i] != "elementwise":
                continue
            in_i = _cluster_inputs(clusters[i])
            for j in range(i + 1, len(clusters)):
                if kinds[j] != "elementwise" or shapes[i] != shapes[j]:
                    continue
                if not (in_i & _cluster_inputs(clusters[j])):
                    continue
                merged = clusters[i] | clusters[j]
                trial = [merged if k == i else cl for k, cl in enumerate(clusters) if k != j]
                if check_partition_acyclic(g, trial):
                    clusters[i] = merged
                    del clusters[j]
                    del kinds[j]
                    del shapes[j]
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)
