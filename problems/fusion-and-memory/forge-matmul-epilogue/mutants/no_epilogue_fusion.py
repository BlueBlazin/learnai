# BUG: fuse_matmul_epilogues returns fuse_reductions(graph) without fusing elementwise epilogues onto matmul kernels.
# ruff: noqa: F821


def fuse_matmul_epilogues(graph: Graph) -> KernelPlan:
    return fuse_reductions(graph)
