# BUG: build_eager_plan delegates to build_fused_plan instead of creating 1-op-per-kernel baseline dispatches.
# ruff: noqa: F821


def build_eager_plan(graph):
    return build_fused_plan(graph)
