# BUG: schedule_with_budget frees dead tensors but never evicts still-needed tensors for rematerialization.
# ruff: noqa: F821


def schedule_with_budget(graph: Graph, memory_budget_bytes: int) -> list[RematStep]:
    typed = infer_types(graph.clone())
    order = typed.topo_sort()
    permanent: set[str] = set()
    live: set[str] = set()
    live_bytes = 0

    for inp in typed.inputs:
        nd = typed.nodes[inp]
        permanent.add(inp)
        live.add(inp)
        if not nd.attrs.get("is_weight", False):
            live_bytes += nd.type.nbytes if nd.type is not None else 0
    for n, nd in typed.nodes.items():
        if nd.op == "const":
            permanent.add(n)
            live.add(n)

    if live_bytes > memory_budget_bytes:
        raise MemoryBudgetError(f"inputs exceed budget {memory_budget_bytes}")

    def _nbytes(name: str) -> int:
        nd = typed.nodes[name]
        if nd.op in VIEW_OPS or nd.op == "const" or nd.attrs.get("is_weight", False):
            return 0
        return nd.type.nbytes if nd.type is not None else 0

    targets = [n for n in order if n not in permanent]
    out_set = set(typed.outputs)
    rem_uses: dict[str, int] = {}
    for n in targets:
        for inp in typed.nodes[n].inputs:
            rem_uses[inp] = rem_uses.get(inp, 0) + 1

    schedule: list[RematStep] = []
    for n in targets:
        need = _nbytes(n)
        if live_bytes + need > memory_budget_bytes:
            raise MemoryBudgetError(f"no eviction: {n!r} exceeds budget")
        live.add(n)
        live_bytes += need
        schedule.append(RematStep("compute", n))
        for inp in typed.nodes[n].inputs:
            rem_uses[inp] -= 1
            if rem_uses[inp] == 0 and inp not in permanent and inp not in out_set and inp in live:
                live.remove(inp)
                live_bytes -= _nbytes(inp)
                schedule.append(RematStep("free", inp))
    verify_remat_schedule(typed, schedule, memory_budget_bytes)
    return schedule
