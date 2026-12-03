# BUG: _build_kernel_from_cluster only emits (cluster_nodes[-1],) as outputs, dropping multi-output siblings and live-out intermediates.
# ruff: noqa: F821


def _build_kernel_from_cluster(
    graph: Graph,
    cluster_nodes: list[str],
    all_clusters: list[set[str]],
    name: str,
    kind: str,
) -> FusedKernel:
    node_set = set(cluster_nodes)
    outputs = (cluster_nodes[-1],)

    input_roots: dict[str, str] = {}
    input_views: dict[str, ViewDescriptor] = {}
    unique_inputs: list[str] = []
    weight_inputs: set[str] = set()
    node_map: dict[str, Node] = {}

    for n in cluster_nodes:
        nd = graph.nodes[n]
        node_map[n] = nd
        for inp in nd.inputs:
            if inp in node_set:
                continue
            inp_node = graph.nodes[inp]
            if inp_node.op == "const":
                node_map[inp] = inp_node
                continue
            root, vd = _resolve_operand_view(graph, inp)
            input_roots[inp] = root
            input_views[inp] = vd
            node_map[inp] = inp_node
            node_map[root] = graph.nodes[root]
            if root not in unique_inputs:
                unique_inputs.append(root)
            if graph.nodes[root].attrs.get("is_weight", False):
                weight_inputs.add(root)

    out_node = graph.nodes[outputs[-1]]
    assert out_node.type is not None
    return FusedKernel(
        name=name,
        kind=kind,
        nodes=tuple(cluster_nodes),
        inputs=tuple(unique_inputs),
        outputs=outputs,
        output_shape=out_node.type.shape,
        node_map=node_map,
        input_views=input_views,
        input_roots=input_roots,
        weight_inputs=frozenset(weight_inputs),
    )
