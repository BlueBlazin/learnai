# BUG: eval_graph computes silu as x / (1 + exp(x)) instead of x / (1 + exp(-x)).
# ruff: noqa: F821
import numpy as np


def eval_graph(graph: Graph, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    graph.validate()
    order = graph.topo_sort()
    env: dict[str, np.ndarray] = {}
    dtype_order = {np.dtype(np.bool_): 0, np.dtype(np.int64): 1, np.dtype(np.float32): 2}

    def _promote_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ra = dtype_order.get(a.dtype, 2)
        rb = dtype_order.get(b.dtype, 2)
        target = [np.bool_, np.int64, np.float32][max(ra, rb)]
        return a.astype(target, copy=False), b.astype(target, copy=False)

    for name in order:
        node = graph.nodes[name]
        op = node.op
        if op == "input":
            if name not in inputs:
                raise GraphError(f"missing runtime input {name!r}")
            arr = np.asarray(inputs[name])
            if node.type is not None:
                arr = arr.astype(DTYPE_TO_NP[node.type.dtype], copy=False)
            env[name] = arr
        elif op == "const":
            env[name] = np.asarray(node.attrs["value"])
        elif op in UNARY_OPS:
            x = env[node.inputs[0]]
            if op == "neg":
                env[name] = -x
            elif op == "exp":
                env[name] = np.exp(x.astype(np.float32))
            elif op == "log":
                env[name] = np.log(x.astype(np.float32))
            elif op == "sqrt":
                env[name] = np.sqrt(x.astype(np.float32))
            elif op == "rsqrt":
                env[name] = (np.float32(1.0) / np.sqrt(x.astype(np.float32))).astype(np.float32)
            elif op == "silu":
                xf = x.astype(np.float32)
                env[name] = (xf / (np.float32(1.0) + np.exp(xf))).astype(np.float32)
            elif op == "relu":
                env[name] = np.maximum(x, np.zeros((), dtype=x.dtype))
            elif op == "tanh":
                env[name] = np.tanh(x.astype(np.float32))
        elif op in BINARY_OPS:
            a, b = env[node.inputs[0]], env[node.inputs[1]]
            if op == "div":
                env[name] = (a.astype(np.float32) / b.astype(np.float32)).astype(np.float32)
            elif op == "pow":
                ap, bp = _promote_pair(a, b)
                env[name] = np.power(ap, bp).astype(np.float32) if ap.dtype == np.float32 else np.power(ap, bp)
            elif op in ("gt", "lt", "eq"):
                ap, bp = _promote_pair(a, b)
                env[name] = np.greater(ap, bp) if op == "gt" else (np.less(ap, bp) if op == "lt" else np.equal(ap, bp))
            else:
                ap, bp = _promote_pair(a, b)
                env[name] = ap + bp if op == "add" else (ap - bp if op == "sub" else ap * bp)
        elif op == "where":
            cond = env[node.inputs[0]].astype(np.bool_)
            ap, bp = _promote_pair(env[node.inputs[1]], env[node.inputs[2]])
            env[name] = np.where(cond, ap, bp)
        elif op in REDUCE_OPS:
            x = env[node.inputs[0]]
            dim = node.attrs.get("dim", None)
            keepdim = bool(node.attrs.get("keepdim", False))
            if op == "sum":
                out_dtype = np.float32 if x.dtype == np.float32 else np.int64
                env[name] = np.sum(x, axis=dim, keepdims=keepdim, dtype=out_dtype)
            else:
                env[name] = np.max(x, axis=dim, keepdims=keepdim)
        elif op == "matmul":
            env[name] = np.matmul(
                env[node.inputs[0]].astype(np.float32),
                env[node.inputs[1]].astype(np.float32),
            ).astype(np.float32)
        elif op == "reshape":
            env[name] = env[node.inputs[0]].reshape(node.attrs["shape"])
        elif op == "permute":
            env[name] = np.transpose(env[node.inputs[0]], node.attrs["dims"])
        elif op == "slice":
            x = env[node.inputs[0]]
            slices = tuple(
                slice(s, e, st)
                for s, e, st in zip(node.attrs["starts"], node.attrs["stops"], node.attrs["steps"])
            )
            env[name] = x[slices]
        elif op == "expand":
            x = env[node.inputs[0]]
            raw = list(node.attrs["shape"])
            pad = len(raw) - x.ndim
            resolved = [x.shape[i - pad] if d == -1 else d for i, d in enumerate(raw)]
            env[name] = np.broadcast_to(x, tuple(resolved))
        elif op == "contiguous":
            env[name] = np.ascontiguousarray(env[node.inputs[0]])
        else:
            raise GraphError(f"unsupported op {op!r}")
    return [np.asarray(env[out]) for out in graph.outputs]
