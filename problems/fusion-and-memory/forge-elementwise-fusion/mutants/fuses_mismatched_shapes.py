# BUG: fuse_elementwise omits output-shape equality checks, merging elementwise ops with different broadcast shapes.
# ruff: noqa: F821


def fuse_elementwise(graph: Graph) -> KernelPlan:
    g = _materialize_view_outputs(fold_views(graph))
    order = g.topo_sort()
    clusters: list[set[str]] = []
    kinds: list[str] = []

    for name in order:
        node = g.nodes[name]
        if node.op in ("input", "const") or node.op in VIEW_OPS:
            continue
        clusters.append({name})
        if node.op in ELEMENTWISE_OPS:
            kinds.append("elementwise")
        elif node.op in REDUCE_OPS:
            kinds.append("reduction")
        elif node.op == "matmul":
            kinds.append("matmul")
        else:
            kinds.append("contiguous")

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
                    if pi is None or pi == ci or kinds[pi] != "elementwise":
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
                if kinds[j] != "elementwise":
                    continue
                if not (in_i & _cluster_inputs(clusters[j])):
                    continue
                merged = clusters[i] | clusters[j]
                trial = [merged if k == i else cl for k, cl in enumerate(clusters) if k != j]
                if check_partition_acyclic(g, trial):
                    clusters[i] = merged
                    del clusters[j]
                    del kinds[j]
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)
