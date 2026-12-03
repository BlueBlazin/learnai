# BUG: edmonds_karp forgets to update reverse residual edges (residual[cur][prev] += bottleneck), yielding suboptimal max flow.
# ruff: noqa: F821


def edmonds_karp(
    capacities: dict[str, dict[str, float]],
    source: str,
    sink: str,
) -> tuple[float, set[str]]:
    residual: dict[str, dict[str, float]] = {}
    for u, nbrs in capacities.items():
        residual.setdefault(u, {})
        for v, cap in nbrs.items():
            residual.setdefault(v, {})
            residual[u][v] = residual[u].get(v, 0.0) + float(cap)
            residual[v].setdefault(u, 0.0)
    residual.setdefault(source, {})
    residual.setdefault(sink, {})

    total_flow = 0.0
    while True:
        parent: dict[str, str | None] = {source: None}
        queue: deque[str] = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for v, cap in residual[u].items():
                if v not in parent and cap > 0.0:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            break
        bottleneck = math.inf
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            bottleneck = min(bottleneck, residual[prev][cur])
            cur = prev
        if math.isinf(bottleneck):
            total_flow = math.inf
            break
        cur = sink
        while cur != source:
            prev = parent[cur]
            assert prev is not None
            residual[prev][cur] -= bottleneck
            cur = prev
        total_flow += bottleneck

    reachable: set[str] = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v, cap in residual[u].items():
            if v not in reachable and cap > 0.0:
                reachable.add(v)
                queue.append(v)
    return total_flow, reachable
