# BUG: replace_all_uses updates node.inputs but forgets to rewrite graph.outputs.
# ruff: noqa: F821


def replace_all_uses(graph: Graph, old: str, new: str) -> None:
    if old not in graph or new not in graph:
        raise GraphError(f"cannot replace {old!r} with {new!r}: node missing")
    for node in graph.nodes.values():
        if old in node.inputs:
            node.inputs = tuple(new if inp == old else inp for inp in node.inputs)
