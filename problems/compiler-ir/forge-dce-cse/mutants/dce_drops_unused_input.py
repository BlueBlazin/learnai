# BUG: eliminate_dead_code deletes unused non-weight runtime input placeholders, breaking the graph input signature.
# ruff: noqa: F821
import numpy as np


def eliminate_dead_code(graph: Graph) -> Graph:
    graph.validate()
    live: set[str] = set()
    stack = list(graph.outputs)
    while stack:
        cur = stack.pop()
        if cur in live:
            continue
        live.add(cur)
        for inp in graph.nodes[cur].inputs:
            if inp not in live:
                stack.append(inp)

    out = Graph()
    for name, node in graph.nodes.items():
        if name not in live:
            continue
        attrs_copy = {
            k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()
        }
        out.nodes[name] = Node(
            name=node.name,
            op=node.op,
            inputs=tuple(node.inputs),
            attrs=attrs_copy,
            type=node.type,
        )
        if node.op == "input":
            out.inputs.append(name)
    out.outputs = list(graph.outputs)
    return out
