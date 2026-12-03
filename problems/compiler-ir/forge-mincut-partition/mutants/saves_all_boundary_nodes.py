# BUG: mincut_partition skips min-cut and saves every forward node directly consumed by backward instead of recomputing cheap intermediates.
# ruff: noqa: F821


def mincut_partition(
    joint_graph: Graph,
    fwd_inputs: list[str] | set[str],
    tangent_inputs: list[str] | set[str],
    banned_ops: tuple[str, ...] = ("matmul",),
) -> tuple[Graph, Graph, list[str]]:
    typed = infer_types(joint_graph.clone())
    tan_in_set = set(tangent_inputs)
    tangent_closure = _find_tangent_closure(typed, tan_in_set)
    order = typed.topo_sort()
    fwd_outs = [o for o in typed.outputs if o not in tangent_closure]
    bwd_outs = [o for o in typed.outputs if o in tangent_closure]

    # Naive boundary save: save every non-tangent node directly consumed by any tangent_closure node
    direct_saved: set[str] = set()
    for name in tangent_closure:
        for inp in typed.nodes[name].inputs:
            if inp not in tangent_closure:
                direct_saved.add(inp)
    saved_names = [name for name in order if name in direct_saved]

    fwd_graph = Graph()
    for name in order:
        if name in tangent_closure:
            continue
        node = typed.nodes[name]
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}
        if node.op == "input":
            fwd_graph.nodes[name] = Node(name, "input", (), attrs, node.type)
            fwd_graph.inputs.append(name)
        else:
            fwd_graph.nodes[name] = Node(name, node.op, tuple(node.inputs), attrs, node.type)
    fwd_graph.set_outputs([*fwd_outs, *saved_names])
    fwd_graph = eliminate_dead_code(fwd_graph)

    bwd_graph = Graph()
    for name in saved_names:
        src_node = typed.nodes[name]
        assert src_node.type is not None
        bwd_graph.add_input(
            name,
            shape=src_node.type.shape,
            dtype=src_node.type.dtype,
            is_weight=bool(src_node.attrs.get("is_weight", False)),
        )
    for name in order:
        if name in tan_in_set and name not in bwd_graph:
            src_node = typed.nodes[name]
            assert src_node.type is not None
            bwd_graph.add_input(name, shape=src_node.type.shape, dtype=src_node.type.dtype, is_weight=False)
    for name in order:
        if name not in tangent_closure or name in bwd_graph:
            continue
        node = typed.nodes[name]
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}
        bwd_graph.nodes[name] = Node(name, node.op, tuple(node.inputs), attrs, node.type)
    bwd_graph.set_outputs(bwd_outs)
    bwd_graph = eliminate_dead_code(bwd_graph)
    return fwd_graph, bwd_graph, saved_names
