# BUG: eliminate_dead_code only removes nodes with zero users once instead of transitive backward reachability, leaving dead chains behind.
# ruff: noqa: F821
import numpy as np


def eliminate_dead_code(graph: Graph) -> Graph:
    graph.validate()
    used_set = set(graph.outputs)
    for node in graph.nodes.values():
        for inp in node.inputs:
            used_set.add(inp)

    out = Graph()
    for name, node in graph.nodes.items():
        keep = name in used_set or (node.op == "input" and not node.attrs.get("is_weight", False))
        if not keep:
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
