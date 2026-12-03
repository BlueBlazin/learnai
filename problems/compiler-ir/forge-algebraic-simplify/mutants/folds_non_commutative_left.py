# BUG: _simplify_once treats sub and div as commutative, wrongly rewriting 0 - x -> x and 1 / x -> x.
# ruff: noqa: F821


def _simplify_once(graph: Graph, *, assume_finite: bool = False) -> tuple[Graph, bool]:
    out = graph.clone()
    changed = False

    def _same_shape_dtype(a_name: str, b_name: str) -> bool:
        ta = out.nodes[a_name].type
        tb = out.nodes[b_name].type
        if ta is None or tb is None:
            return True
        return ta.shape == tb.shape and ta.dtype == tb.dtype

    for name in out.topo_sort():
        if name not in out.nodes:
            continue
        node = out.nodes[name]
        op = node.op
        if op == "add":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 0.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 0.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True
        elif op == "sub":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 0.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 0.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True
            elif assume_finite and a == b and node.type is not None:
                arr = np.zeros(node.type.shape, dtype=DTYPE_TO_NP[node.type.dtype])
                out.nodes[name] = Node(name, "const", (), {"value": arr}, node.type)
                changed = True
        elif op == "mul":
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 1.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 1.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True
            elif assume_finite and (
                _is_scalar_const(out.nodes[a], 0.0) or _is_scalar_const(out.nodes[b], 0.0)
            ) and node.type is not None:
                arr = np.zeros(node.type.shape, dtype=DTYPE_TO_NP[node.type.dtype])
                out.nodes[name] = Node(name, "const", (), {"value": arr}, node.type)
                changed = True
        elif op in ("div", "pow"):
            a, b = node.inputs
            if _is_scalar_const(out.nodes[b], 1.0) and _same_shape_dtype(a, name):
                replace_all_uses(out, name, a)
                changed = True
            elif _is_scalar_const(out.nodes[a], 1.0) and _same_shape_dtype(b, name):
                replace_all_uses(out, name, b)
                changed = True
        elif op == "neg":
            src = out.nodes[node.inputs[0]]
            if src.op == "neg":
                replace_all_uses(out, name, src.inputs[0])
                changed = True
        elif op == "reshape":
            src = out.nodes[node.inputs[0]]
            if src.type is not None and node.type is not None and src.type.shape == node.type.shape:
                replace_all_uses(out, name, src.name)
                changed = True
            elif src.op == "reshape":
                node.inputs = src.inputs
                changed = True
        elif op == "permute":
            src = out.nodes[node.inputs[0]]
            dims = tuple(node.attrs["dims"])
            if dims == tuple(range(len(dims))):
                replace_all_uses(out, name, src.name)
                changed = True
            elif src.op == "permute":
                src_dims = tuple(src.attrs["dims"])
                node.inputs = src.inputs
                node.attrs["dims"] = tuple(src_dims[d] for d in dims)
                changed = True
        elif op == "expand":
            src = out.nodes[node.inputs[0]]
            if src.type is not None and node.type is not None and src.type.shape == node.type.shape:
                replace_all_uses(out, name, src.name)
                changed = True
        elif op == "contiguous":
            src = out.nodes[node.inputs[0]]
            if src.op == "contiguous":
                replace_all_uses(out, name, src.name)
                changed = True
    return eliminate_dead_code(out), changed
