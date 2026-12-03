# BUG: users returns duplicate consumer names when a node consumes the same producer twice.
# ruff: noqa: F821


class Graph:
    def users(self, name: str) -> list[str]:
        if name not in self.nodes:
            raise GraphError(f"unknown node {name!r}")
        out: list[str] = []
        for n in self.nodes.values():
            for inp in n.inputs:
                if inp == name:
                    out.append(n.name)
        return out
