# BUG: fuse_matmul_epilogues skips check_partition_acyclic before merging epilogues, creating cycles across a second matmul barrier.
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
                lo, hi = min(mi, ci), max(mi, ci)
                clusters[lo] = clusters[mi] | clusters[ci]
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
