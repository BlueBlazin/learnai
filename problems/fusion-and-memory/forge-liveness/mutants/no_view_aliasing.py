# BUG: resolve_buffer_root returns name directly without following view_root or VIEW_OPS chains.
# ruff: noqa: F821


def resolve_buffer_root(graph: Graph, name: str) -> str:
    return name
