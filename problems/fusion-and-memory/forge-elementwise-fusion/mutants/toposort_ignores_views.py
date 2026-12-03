# BUG: _toposort_clusters ignores dependencies passing through VIEW_OPS, misordering clusters connected by a zero-copy view.
# ruff: noqa: F821


def _toposort_clusters(graph: Graph, clusters: list[set[str]]) -> list[set[str]]:
    node_to_cid: dict[str, int] = {}
    for cid, cl in enumerate(clusters):
        for n in cl:
            node_to_cid[n] = cid

    num = len(clusters)
    indeg = [0] * num
    adj: list[list[int]] = [[] for _ in range(num)]
    seen_edges: set[tuple[int, int]] = set()
    for cid, cl in enumerate(clusters):
        for n in cl:
            for inp in graph.nodes[n].inputs:
                src = node_to_cid.get(inp)
                if src is not None and src != cid and (src, cid) not in seen_edges:
                    seen_edges.add((src, cid))
                    adj[src].append(cid)
                    indeg[cid] += 1

    queue: deque[int] = deque(i for i, d in enumerate(indeg) if d == 0)
    result: list[set[str]] = []
    while queue:
        cur = queue.popleft()
        result.append(clusters[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    if len(result) != num:
        raise GraphError("fused cluster partition contains a cycle")
    return result
