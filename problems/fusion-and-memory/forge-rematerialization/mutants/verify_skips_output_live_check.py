# BUG: verify_remat_schedule forgets to verify that every graph output is still live at the end.
# ruff: noqa: F821


def verify_remat_schedule(
    graph: Graph,
    schedule: list[RematStep],
    memory_budget_bytes: int,
) -> tuple[int, int]:
    typed = infer_types(graph.clone())
    live: set[str] = set()
    live_bytes = 0
    for inp in typed.inputs:
        nd = typed.nodes[inp]
        live.add(inp)
        if not nd.attrs.get("is_weight", False):
            live_bytes += nd.type.nbytes if nd.type is not None else 0
    for n, nd in typed.nodes.items():
        if nd.op == "const":
            live.add(n)

    peak = live_bytes
    if peak > memory_budget_bytes:
        raise MemoryBudgetError(f"initial inputs exceed {memory_budget_bytes}")

    total_flops = 0
    for step in schedule:
        if step.name not in typed.nodes:
            raise GraphError(f"unknown node {step.name!r}")
        nd = typed.nodes[step.name]
        if step.action == "compute":
            for inp in nd.inputs:
                if inp not in live:
                    raise GraphError(f"input {inp!r} not live")
            if step.name not in live:
                live.add(step.name)
                if nd.op not in VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight"):
                    live_bytes += nd.type.nbytes if nd.type is not None else 0
            total_flops += estimate_op_flops(nd, typed)
            peak = max(peak, live_bytes)
            if live_bytes > memory_budget_bytes:
                raise MemoryBudgetError(f"exceeded {memory_budget_bytes}")
        elif step.action == "free":
            if step.name not in live:
                raise GraphError(f"cannot free {step.name!r}")
            live.remove(step.name)
            if nd.op not in VIEW_OPS and nd.op != "const" and not nd.attrs.get("is_weight"):
                live_bytes -= nd.type.nbytes if nd.type is not None else 0
        else:
            raise GraphError(f"unknown action {step.action!r}")

    return peak, total_flops
