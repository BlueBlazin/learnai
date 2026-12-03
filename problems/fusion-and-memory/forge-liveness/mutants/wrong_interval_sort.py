# BUG: compute_liveness sorts intervals by name alone instead of (birth, name).
# ruff: noqa: F821


def compute_liveness(plan: KernelPlan) -> list[LiveInterval]:
    graph = plan.graph
    num_steps = len(plan.kernels)
    birth: dict[str, int] = {}
    death: dict[str, int] = {}

    for inp in graph.inputs:
        node = graph.nodes[inp]
        if node.attrs.get("is_weight", False):
            continue
        birth[inp] = 0
        death[inp] = 0

    for step, kernel in enumerate(plan.kernels):
        for inp in kernel.inputs:
            root = resolve_buffer_root(graph, inp)
            if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
                continue
            birth.setdefault(root, 0)
            death[root] = max(death.get(root, step), step)
        for out in kernel.outputs:
            root = resolve_buffer_root(graph, out)
            birth.setdefault(root, step)
            death[root] = max(death.get(root, step), step)

    for out in plan.outputs:
        root = resolve_buffer_root(graph, out)
        if graph.nodes[root].attrs.get("is_weight", False) or graph.nodes[root].op == "const":
            continue
        birth.setdefault(root, 0)
        death[root] = num_steps

    intervals: list[LiveInterval] = []
    for name in sorted(birth):
        nd = graph.nodes[name]
        nbytes = nd.type.nbytes if nd.type is not None else 0
        intervals.append(LiveInterval(name=name, birth=birth[name], death=death[name], nbytes=nbytes, root=name))
    return intervals
