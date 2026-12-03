# BUG: fold_views elides contiguous whenever in_view.is_contiguous() is True, ignoring non-zero offset from slicing.
# ruff: noqa: F821


def fold_views(graph: Graph) -> Graph:
    src = infer_types(graph.clone())
    out = Graph()
    remap: dict[str, str] = {}
    views: dict[str, ViewDescriptor] = {}
    roots: dict[str, str] = {}
    copy_counter = 0

    for name in src.topo_sort():
        node = src.nodes[name]
        op = node.op
        mapped_inputs = tuple(remap.get(inp, inp) for inp in node.inputs)
        attrs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in node.attrs.items()}

        if op == "input":
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, (), attrs, node.type)
            out.inputs.append(name)
            views[name] = vd
            roots[name] = name
        elif op == "const":
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, (), attrs, node.type)
            views[name] = vd
            roots[name] = name
        elif op == "contiguous":
            inp = mapped_inputs[0]
            in_view = views[inp]
            if in_view.is_contiguous():
                remap[name] = inp
            else:
                assert node.type is not None
                vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
                attrs["view"] = vd
                attrs["view_root"] = name
                attrs["source_view"] = in_view
                attrs["source_root"] = roots[inp]
                out.nodes[name] = Node(name, "contiguous", (inp,), attrs, node.type)
                views[name] = vd
                roots[name] = name
        elif op in VIEW_OPS:
            inp = mapped_inputs[0]
            in_view = views[inp]
            in_root = roots[inp]
            if op == "permute":
                vd = in_view.compose_permute(tuple(attrs["dims"]))
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype))
                views[name] = vd
                roots[name] = in_root
            elif op == "slice":
                vd = in_view.compose_slice(tuple(attrs["starts"]), tuple(attrs["stops"]), tuple(attrs["steps"]))
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype))
                views[name] = vd
                roots[name] = in_root
            elif op == "expand":
                vd = in_view.compose_expand(tuple(attrs["shape"]))
                attrs["view"] = vd
                attrs["view_root"] = in_root
                out.nodes[name] = Node(name, op, (inp,), attrs, TensorType(vd.shape, vd.strides, vd.dtype))
                views[name] = vd
                roots[name] = in_root
            elif op == "reshape":
                composed = in_view.try_compose_reshape(tuple(attrs["shape"]))
                if composed is not None:
                    attrs["view"] = composed
                    attrs["view_root"] = in_root
                    out.nodes[name] = Node(
                        name, op, (inp,), attrs, TensorType(composed.shape, composed.strides, composed.dtype)
                    )
                    views[name] = composed
                    roots[name] = in_root
                else:
                    copy_name = f"{name}_contig_{copy_counter}"
                    while copy_name in out.nodes or copy_name in src.nodes:
                        copy_counter += 1
                        copy_name = f"{name}_contig_{copy_counter}"
                    copy_counter += 1
                    copy_vd = ViewDescriptor.contiguous(in_view.shape, in_view.dtype)
                    copy_type = TensorType.contiguous(in_view.shape, in_view.dtype)
                    out.nodes[copy_name] = Node(
                        copy_name,
                        "contiguous",
                        (inp,),
                        {"view": copy_vd, "view_root": copy_name, "source_view": in_view, "source_root": in_root},
                        copy_type,
                    )
                    views[copy_name] = copy_vd
                    roots[copy_name] = copy_name
                    reshaped = copy_vd.try_compose_reshape(tuple(attrs["shape"]))
                    assert reshaped is not None
                    attrs["view"] = reshaped
                    attrs["view_root"] = copy_name
                    out.nodes[name] = Node(
                        name, op, (copy_name,), attrs, TensorType(reshaped.shape, reshaped.strides, reshaped.dtype)
                    )
                    views[name] = reshaped
                    roots[name] = copy_name
        else:
            assert node.type is not None
            vd = ViewDescriptor.contiguous(node.type.shape, node.type.dtype)
            attrs["view"] = vd
            attrs["view_root"] = name
            out.nodes[name] = Node(name, op, mapped_inputs, attrs, node.type)
            views[name] = vd
            roots[name] = name

    out.outputs = [remap.get(o, o) for o in src.outputs]
    return out
