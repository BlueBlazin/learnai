# BUG: _find_tangent_closure only adds direct 1-hop consumers of tangent_inputs instead of full transitive closure.
# ruff: noqa: F821


def _find_tangent_closure(graph: Graph, tangent_inputs: set[str]) -> set[str]:
    closure: set[str] = set(tangent_inputs)
    for name in graph.topo_sort():
        if name in closure:
            continue
        if any(inp in tangent_inputs for inp in graph.nodes[name].inputs):
            closure.add(name)
    return closure
