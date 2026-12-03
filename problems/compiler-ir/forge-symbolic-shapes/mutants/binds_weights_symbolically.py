# BUG: infer_symbolic_shapes binds immutable weight inputs (is_weight=True) symbolically instead of keeping concrete shapes.
# ruff: noqa: F821


def infer_symbolic_shapes(
    graph: Graph,
    env: ShapeEnv,
) -> dict[str, tuple[int | SymDim, ...]]:
    graph.validate()
    sym_shapes: dict[str, tuple[int | SymDim, ...]] = {}

    def _hint(d: int | SymDim) -> int:
        return d if isinstance(d, int) else d.eval(env.hints)

    def _broadcast_sym(
        sa: tuple[int | SymDim, ...], sb: tuple[int | SymDim, ...]
    ) -> tuple[int | SymDim, ...]:
        n = max(len(sa), len(sb))
        pa: tuple[int | SymDim, ...] = (1,) * (n - len(sa)) + sa
        pb: tuple[int | SymDim, ...] = (1,) * (n - len(sb)) + sb
        out: list[int | SymDim] = []
        for da, db in zip(pa, pb):
            if da == 1:
                out.append(db)
            elif db == 1:
                out.append(da)
            else:
                out.append(env.require_equal(da, db))
        return tuple(out)

    for name in graph.topo_sort():
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if node.type is None:
                raise ShapeError(f"input {name!r} has no TensorType")
            sym_shapes[name] = env.bind_shape(name, node.type.shape)
        elif op == "const":
            assert node.type is not None
            sym_shapes[name] = node.type.shape
        elif op in UNARY_OPS or op == "contiguous":
            sym_shapes[name] = sym_shapes[node.inputs[0]]
        elif op in BINARY_OPS:
            sym_shapes[name] = _broadcast_sym(
                sym_shapes[node.inputs[0]], sym_shapes[node.inputs[1]]
            )
        elif op == "where":
            s0 = _broadcast_sym(sym_shapes[node.inputs[1]], sym_shapes[node.inputs[2]])
            sym_shapes[name] = _broadcast_sym(sym_shapes[node.inputs[0]], s0)
        elif op in REDUCE_OPS:
            in_s = sym_shapes[node.inputs[0]]
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            if dim is None:
                sym_shapes[name] = (1,) * len(in_s) if keepdim else ()
            else:
                dims = (dim,) if isinstance(dim, int) else tuple(dim)
                norm = {d if d >= 0 else len(in_s) + d for d in dims}
                out_s: list[int | SymDim] = []
                for i, d in enumerate(in_s):
                    if i in norm:
                        if keepdim:
                            out_s.append(1)
                    else:
                        out_s.append(d)
                sym_shapes[name] = tuple(out_s)
        elif op == "matmul":
            sa, sb = sym_shapes[node.inputs[0]], sym_shapes[node.inputs[1]]
            env.require_equal(sa[-1], sb[-2])
            batch = _broadcast_sym(sa[:-2], sb[:-2])
            sym_shapes[name] = (*batch, sa[-2], sb[-1])
        elif op == "permute":
            in_s = sym_shapes[node.inputs[0]]
            dims = tuple(node.attrs["dims"])
            sym_shapes[name] = tuple(in_s[d] for d in dims)
        else:
            assert node.type is not None
            sym_shapes[name] = node.type.shape
    return sym_shapes
