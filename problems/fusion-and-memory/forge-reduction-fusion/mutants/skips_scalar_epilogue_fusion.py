# BUG: fuse_reductions fuses prologues and row epilogues but skips scalar epilogues matching the reduction output shape.
# ruff: noqa: F821


def fuse_reductions(graph: Graph) -> KernelPlan:
    base = fuse_elementwise(graph)
    g = base.graph
    clusters = [set(k.nodes) for k in base.kernels]
    kinds = [k.kind for k in base.kernels]

    def _try_merge(ri: int, ci: int, role: str) -> bool:
        if not _can_fuse_into_reduction(g, clusters[ri], clusters[ci], role):
            return False
        merged = clusters[ri] | clusters[ci]
        trial = [
            merged if k == min(ri, ci) else cl
            for k, cl in enumerate(clusters)
            if k != max(ri, ci)
        ]
        if not check_partition_acyclic(g, trial):
            return False
        lo, hi = min(ri, ci), max(ri, ci)
        clusters[lo] = merged
        kinds[lo] = "reduction"
        del clusters[hi]
        del kinds[hi]
        return True

    changed = True
    while changed:
        changed = False
        node_to_cid = {n: i for i, cl in enumerate(clusters) for n in cl}
        for ri in range(len(clusters)):
            if kinds[ri] != "reduction":
                continue
            for n in list(clusters[ri]):
                if g.nodes[n].op not in REDUCE_OPS and g.nodes[n].op not in ELEMENTWISE_OPS:
                    continue
                for inp in g.nodes[n].inputs:
                    root, _ = _resolve_operand_view(g, inp)
                    pi = node_to_cid.get(root)
                    if pi is None or pi == ri or kinds[pi] != "elementwise":
                        continue
                    if _try_merge(ri, pi, "prologue"):
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue

        for ri in range(len(clusters)):
            if kinds[ri] != "reduction":
                continue
            for ci in range(len(clusters)):
                if ci == ri or kinds[ci] != "elementwise":
                    continue
                feeds_ci = any(
                    _resolve_operand_view(g, inp)[0] in clusters[ri]
                    for n in clusters[ci]
                    for inp in g.nodes[n].inputs
                    if g.nodes[inp].op != "const"
                )
                if feeds_ci and _try_merge(ri, ci, "row_epilogue"):
                    changed = True
                    break
            if changed:
                break

    return _plan_from_clusters(g, clusters, kinds)
