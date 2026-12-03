# BUG: fold_constants skips eliminate_dead_code, leaving dead folded constant operands in the graph.
# ruff: noqa: F821


def fold_constants(graph: Graph) -> Graph:
    out = graph.clone()
    const_vals: dict[str, np.ndarray] = {}
    for name in out.topo_sort():
        node = out.nodes[name]
        if node.op == "const":
            const_vals[name] = np.asarray(node.attrs["value"])
        elif node.op != "input" and node.inputs and all(inp in const_vals for inp in node.inputs):
            val = _eval_single_node_via_graph(node, const_vals)
            dt = (
                "bool"
                if val.dtype == np.bool_
                else "int64"
                if np.issubdtype(val.dtype, np.integer)
                else "float32"
            )
            arr = np.ascontiguousarray(val.astype(DTYPE_TO_NP[dt], copy=False))
            out.nodes[name] = Node(
                name=name,
                op="const",
                inputs=(),
                attrs={"value": arr},
                type=TensorType.contiguous(arr.shape, dt),
            )
            const_vals[name] = arr
    return out
