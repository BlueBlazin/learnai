# BUG: _cse_key omits operation attributes (such as dim, keepdim, dims, shape), falsely merging distinct reductions or views.
# ruff: noqa: F821
from typing import Any


def _cse_key(node: Node) -> tuple[Any, ...] | None:
    if node.op == "input":
        return None
    if node.op == "const":
        return ("const", _const_key(node))
    inputs = tuple(sorted(node.inputs)) if node.op in COMMUTATIVE_OPS else tuple(node.inputs)
    return (node.op, inputs, ())
