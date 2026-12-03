# BUG: infer_types keeps dtype bool for sum on bool tensors instead of promoting to int64.
# ruff: noqa: F821
import numpy as np


def infer_types(graph: Graph) -> Graph:
    graph.validate()
    for name in graph.topo_sort():
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if node.type is None:
                raise ShapeError(f"input node {name!r} has no TensorType")
        elif op == "const":
            if node.type is None:
                arr = np.asarray(node.attrs["value"])
                dt = (
                    "bool"
                    if arr.dtype == np.bool_
                    else "int64"
                    if np.issubdtype(arr.dtype, np.integer)
                    else "float32"
                )
                node.type = TensorType.contiguous(arr.shape, dt)
        elif op in UNARY_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            dt = in_t.dtype if op in ("neg", "relu") else "float32"
            node.type = TensorType.contiguous(in_t.shape, dt)
        elif op in BINARY_OPS:
            ta = graph.nodes[node.inputs[0]].type
            tb = graph.nodes[node.inputs[1]].type
            assert ta is not None and tb is not None
            out_shape = broadcast_shapes(ta.shape, tb.shape)
            if op in ("gt", "lt", "eq"):
                dt = "bool"
            elif op == "div":
                dt = "float32"
            else:
                dt = promote_dtype(ta.dtype, tb.dtype)
            node.type = TensorType.contiguous(out_shape, dt)
        elif op == "where":
            tc = graph.nodes[node.inputs[0]].type
            ta = graph.nodes[node.inputs[1]].type
            tb = graph.nodes[node.inputs[2]].type
            assert tc is not None and ta is not None and tb is not None
            if tc.dtype != "bool":
                raise ShapeError(f"where condition must be bool, got {tc.dtype!r}")
            out_shape = broadcast_shapes(tc.shape, broadcast_shapes(ta.shape, tb.shape))
            node.type = TensorType.contiguous(out_shape, promote_dtype(ta.dtype, tb.dtype))
        elif op in REDUCE_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            out_shape = infer_reduce_shape(in_t.shape, dim, keepdim)
            node.type = TensorType.contiguous(out_shape, in_t.dtype)
        elif op == "matmul":
            ta = graph.nodes[node.inputs[0]].type
            tb = graph.nodes[node.inputs[1]].type
            assert ta is not None and tb is not None
            out_shape = infer_matmul_shape(ta.shape, tb.shape)
            node.type = TensorType.contiguous(out_shape, "float32")
        elif op in VIEW_OPS:
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            node.type = infer_view_type(in_t, op, node.attrs)
        elif op == "contiguous":
            in_t = graph.nodes[node.inputs[0]].type
            assert in_t is not None
            node.type = TensorType.contiguous(in_t.shape, in_t.dtype)
        else:
            raise ShapeError(f"unsupported op {op!r}")
    return graph
