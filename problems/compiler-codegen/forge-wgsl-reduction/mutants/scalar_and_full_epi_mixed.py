# BUG: _partition_reduction_kernel puts all post-reduction nodes into scalar_epi, losing full-row broadcast epilogues.
# ruff: noqa: F821


def _partition_reduction_kernel(
    kernel: FusedKernel,
) -> tuple[list[str], str, list[str], list[str]]:
    red_names = [n for n in kernel.nodes if kernel.node_map[n].op in REDUCE_OPS]
    if len(red_names) != 1:
        raise GraphError(f"reduction kernel {kernel.name!r} must have 1 reduce op, got {red_names}")
    red_name = red_names[0]
    red_idx = kernel.nodes.index(red_name)
    prologue = list(kernel.nodes[:red_idx])
    scalar_epi = list(kernel.nodes[red_idx + 1 :])
    return prologue, red_name, scalar_epi, []
