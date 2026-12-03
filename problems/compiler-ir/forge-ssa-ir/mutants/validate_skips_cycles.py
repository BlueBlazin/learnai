# BUG: validate checks node keys, ops, and outputs but forgets to check missing inputs and acyclicity via topo_sort.
# ruff: noqa: F821


class Graph:
    def validate(self) -> None:
        for name, node in self.nodes.items():
            if node.name != name:
                raise GraphError(f"node key {name!r} does not match node.name {node.name!r}")
            if node.op not in ALL_OPS:
                raise GraphError(f"node {name!r} has unknown op {node.op!r}")
        for out in self.outputs:
            if out not in self.nodes:
                raise GraphError(f"unknown output node {out!r}")
