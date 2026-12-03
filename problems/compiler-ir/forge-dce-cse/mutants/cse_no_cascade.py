# BUG: eliminate_common_subexpressions computes keys before remapping inputs, failing to merge downstream expressions whose operands were merged.
# ruff: noqa: F821
from typing import Any


def eliminate_common_subexpressions(graph: Graph) -> Graph:
    out = graph.clone()
    seen: dict[tuple[Any, ...], str] = {}
    remap: dict[str, str] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        key = _cse_key(node)
        node.inputs = tuple(remap.get(inp, inp) for inp in node.inputs)
        if key is None:
            continue
        if key in seen:
            remap[name] = seen[key]
        else:
            seen[key] = name
    out.outputs = [remap.get(o, o) for o in out.outputs]
    return eliminate_dead_code(out)
