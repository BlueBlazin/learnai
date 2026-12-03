# BUG: schedule_kernels returns the input kernel order unchanged instead of minimizing peak live activation bytes.
# ruff: noqa: F821


def schedule_kernels(plan: KernelPlan) -> KernelPlan:
    return KernelPlan(graph=plan.graph, kernels=list(plan.kernels), outputs=list(plan.outputs))
