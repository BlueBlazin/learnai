# BUG: _build_partition_flow_graph omits the source -> X__in = inf edge for banned_ops, allowing banned matmul ops to be recomputed in backward.
# ruff: noqa: F821


def _build_partition_flow_graph(
    graph: Graph,
    fwd_inputs: set[str],
    tangent_closure: set[str],
    banned_ops: tuple[str, ...] | set[str],
) -> dict[str, dict[str, float]]:
    source = "__source__"
    sink = "__sink__"
    caps: dict[str, dict[str, float]] = {source: {}, sink: {}}
    fwd_outputs = {o for o in graph.outputs if o not in tangent_closure}

    def _add_edge(u: str, v: str, cap: float) -> None:
        caps.setdefault(u, {})
        caps.setdefault(v, {})
        caps[u][v] = max(caps[u].get(v, 0.0), cap) if math.isinf(cap) else caps[u].get(v, 0.0) + cap

    for name, node in graph.nodes.items():
        u_in = f"{name}__in"
        u_out = f"{name}__out"
        caps.setdefault(u_in, {})
        caps.setdefault(u_out, {})
        if name in tangent_closure:
            _add_edge(u_in, sink, math.inf)
        else:
            if name in fwd_inputs or node.op == "input" or node.op == "const" or name in fwd_outputs:
                _add_edge(source, u_in, math.inf)
            _add_edge(u_in, u_out, _node_save_cost(node))

    for name, node in graph.nodes.items():
        v_in = f"{name}__in"
        for inp in node.inputs:
            _add_edge(f"{inp}__out", v_in, math.inf)
    return caps
