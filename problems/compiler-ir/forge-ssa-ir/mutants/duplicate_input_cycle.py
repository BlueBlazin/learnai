# BUG: topo_sort sets indegree to len(node.inputs) while decrementing once per deduplicated user, falsely reporting a cycle on nodes like mul(x, x).
# ruff: noqa: F821
from collections import deque


class Graph:
    def topo_sort(self) -> list[str]:
        indegree: dict[str, int] = {}
        for name, node in self.nodes.items():
            for inp in node.inputs:
                if inp not in self.nodes:
                    raise GraphError(f"node {name!r} references unknown input {inp!r}")
            indegree[name] = len(node.inputs)
        queue: deque[str] = deque(name for name, deg in indegree.items() if deg == 0)
        order: list[str] = []
        while queue:
            cur = queue.popleft()
            order.append(cur)
            for nxt in self.users(cur):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self.nodes):
            raise GraphError("graph contains a cycle")
        return order
