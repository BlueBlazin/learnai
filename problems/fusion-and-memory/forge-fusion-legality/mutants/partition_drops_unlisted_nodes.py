# BUG: check_partition_acyclic drops nodes not listed in clusters instead of treating them as singletons, missing cycles through unlisted nodes.
# ruff: noqa: F821


def check_partition_acyclic(graph: Graph, clusters: list[set[str]]) -> bool:
    node_to_cid: dict[str, int] = {}
    for cid, cl in enumerate(clusters):
        for n in cl:
            node_to_cid[n] = cid
    num = len(clusters)
    indeg = [0] * num
    adj: list[set[int]] = [set() for _ in range(num)]
    for name, node in graph.nodes.items():
        if name not in node_to_cid:
            continue
        dst = node_to_cid[name]
        for inp in node.inputs:
            if inp not in node_to_cid:
                continue
            src = node_to_cid[inp]
            if src != dst and dst not in adj[src]:
                adj[src].add(dst)
                indeg[dst] += 1
    queue: deque[int] = deque(i for i, d in enumerate(indeg) if d == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)
    return visited == num
