# BUG: fuse_matmul_epilogues skips merging independent same-shape contiguous copy kernels.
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
                if ci == mi or kinds[ci] != "elementwise":
                    continue
                if not _can_fuse_matmul_epilogue(g, clusters[mi], clusters[ci]):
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

    return _plan_from_clusters(g, clusters, kinds)
