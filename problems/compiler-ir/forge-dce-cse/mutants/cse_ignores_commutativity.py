# BUG: _cse_key does not canonicalize operand order for commutative ops add, mul, and eq, missing duplicates like add(b, a).
# ruff: noqa: F821
from typing import Any


def _cse_key(node: Node) -> tuple[Any, ...] | None:
    if node.op == "input":
        return None
    if node.op == "const":
        return ("const", _const_key(node))
    inputs = tuple(node.inputs)
    semantic_keys = ("dim", "keepdim", "shape", "dims", "starts", "stops", "steps")
    attrs_items = tuple(
        (k, tuple(v) if isinstance(v, list) else v)
        for k in semantic_keys
        if k in node.attrs
        for v in (node.attrs[k],)
    )
    return (node.op, inputs, attrs_items)
