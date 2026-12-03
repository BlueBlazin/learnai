# BUG: schedule_with_budget evicts the highest recompute-cost-per-byte tensor instead of the lowest.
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

    def _recompute_cost(name: str, current_live: set[str]) -> int:
        visited: set[str] = set()
        cost = 0
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur in visited or (cur in current_live and cur != name):
                continue
            visited.add(cur)
            nd = typed.nodes[cur]
            cost += max(1, estimate_op_flops(nd, typed))
            for inp in nd.inputs:
                if inp not in current_live:
                    stack.append(inp)
        return cost

    schedule: list[RematStep] = []
    targets = [n for n in order if n not in permanent]
    out_set = set(typed.outputs)

    ancestors: dict[str, set[str]] = {n: set() for n in order}
    for n in order:
        for inp in typed.nodes[n].inputs:
            ancestors[n].add(inp)
            ancestors[n].update(ancestors[inp])

    def _needed_later(from_idx: int) -> set[str]:
        needed = set(out_set)
        for j in range(from_idx, len(targets)):
            t = targets[j]
            needed.add(t)
            needed.update(ancestors[t])
        return needed

    def _free_dead(pinned: set[str], future_needed: set[str]) -> None:
        nonlocal live_bytes
        for v in list(live):
            if v in permanent or v in pinned or v in future_needed:
                continue
            live.remove(v)
            live_bytes -= _nbytes(v)
            schedule.append(RematStep("free", v))

    def _ensure_live(name: str, pinned: set[str], future_needed: set[str], depth: int = 0) -> None:
        nonlocal live_bytes
        if name in live:
            return
        if depth > len(order) * 4:
            raise MemoryBudgetError(f"cannot fit {name!r}")
        nd = typed.nodes[name]
        req_inputs = list(dict.fromkeys(nd.inputs))
        local_pinned = set(pinned)
        for inp in req_inputs:
            _ensure_live(inp, local_pinned, future_needed | set(req_inputs), depth + 1)
            local_pinned.add(inp)

        need = _nbytes(name)
        _free_dead(local_pinned, future_needed | {name})

        while live_bytes + need > memory_budget_bytes:
            candidates = [
                v for v in live if v not in permanent and v not in local_pinned and _nbytes(v) > 0
            ]
            if not candidates:
                raise MemoryBudgetError(f"node {name!r} cannot fit")
            # BUG: negated cost per byte -> evicts the most expensive op first
            victim = min(
                candidates,
                key=lambda v: (
                    1 if v in out_set else 0,
                    -_recompute_cost(v, live) / max(1, _nbytes(v)),
                    -_nbytes(v),
                    v,
                ),
            )
            live.remove(victim)
            live_bytes -= _nbytes(victim)
            schedule.append(RematStep("free", victim))

        live.add(name)
        live_bytes += need
        schedule.append(RematStep("compute", name))

    for idx, target in enumerate(targets):
        future = _needed_later(idx + 1)
        _ensure_live(target, set(), future | {target})
        _free_dead(set(), future)

    out_pinned: set[str] = set()
    for out in typed.outputs:
        _ensure_live(out, out_pinned, out_set)
        out_pinned.add(out)
    _free_dead(out_set, out_set)

    verify_remat_schedule(typed, schedule, memory_budget_bytes)
    return schedule
