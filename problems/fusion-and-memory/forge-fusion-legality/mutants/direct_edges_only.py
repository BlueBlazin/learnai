# BUG: ReachabilityMap.from_graph records only direct inputs/users instead of the full transitive closure.
# ruff: noqa: F821


class ReachabilityMap:
    @classmethod
    def from_graph(cls, graph: Graph) -> ReachabilityMap:
        order = graph.topo_sort()
        anc: dict[str, set[str]] = {n: set() for n in order}
        for n in order:
            for inp in graph.nodes[n].inputs:
                anc[n].add(inp)
        desc: dict[str, set[str]] = {n: set() for n in order}
        for n in order:
            for a in anc[n]:
                desc[a].add(n)
        return cls(
            order,
            {k: frozenset(v) for k, v in anc.items()},
            {k: frozenset(v) for k, v in desc.items()},
        )
