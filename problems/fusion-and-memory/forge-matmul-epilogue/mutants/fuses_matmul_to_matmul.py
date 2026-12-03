# BUG: fuse_matmul_epilogues illegally merges adjacent matmul -> matmul clusters into one kernel.
# ruff: noqa: F821


def fuse_matmul_epilogues(graph: Graph) -> KernelPlan:
    base = fuse_reductions(graph)
    g = base.graph
    clusters = [set(k.nodes) for k in base.kernels]
    kinds = [k.kind for k in base.kernels]

    changed = True
    while changed:
        changed = False
        for mi in range(len(clusters)):
            if kinds[mi] != "matmul":
                continue
            for ci in range(len(clusters)):
                if ci == mi:
                    continue
                if kinds[ci] == "elementwise" and _can_fuse_matmul_epilogue(g, clusters[mi], clusters[ci]):
                    pass
                elif kinds[ci] == "matmul":
                    consumes = any(
                        _resolve_operand_view(g, inp)[0] in clusters[mi]
                        for n in clusters[ci]
                        for inp in g.nodes[n].inputs
                        if g.nodes[inp].op != "const"
                    )
                    if not consumes:
                        continue
                else:
                    continue
                merged = clusters[mi] | clusters[ci]
                trial = [
                    merged if k == min(mi, ci) else cl
                    for k, cl in enumerate(clusters)
                    if k != max(mi, ci)
                ]
                if check_partition_acyclic(g, trial):
                    lo, hi = min(mi, ci), max(mi, ci)
                    clusters[lo] = merged
                    kinds[lo] = "matmul"
                    del clusters[hi]
                    del kinds[hi]
                    changed = True
                    break
            if changed:
                break

    changed = True
    while changed:
        changed = False
        for i in range(len(clusters)):
            if kinds[i] != "contiguous":
                continue
            sh_i = g.nodes[next(iter(clusters[i]))].type.shape
            for j in range(i + 1, len(clusters)):
                if kinds[j] != "contiguous":
                    continue
                sh_j = g.nodes[next(iter(clusters[j]))].type.shape
                if sh_i != sh_j:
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
