# BUG: _lower_fx_linear ignores module.bias even when bias is not None.
# ruff: noqa: F821
import numpy as np
from torch import nn


def _lower_fx_linear(
    graph: Graph,
    weights: dict[str, np.ndarray],
    name: str,
    x_name: str,
    module: nn.Linear,
    target: str,
) -> tuple[str, tuple[int, ...]]:
    w_name = f"{target}.weight"
    w_arr = np.ascontiguousarray(module.weight.detach().cpu().numpy().astype(np.float32))
    if w_name not in graph:
        graph.add_input(w_name, shape=w_arr.shape, dtype="float32", is_weight=True)
        weights[w_name] = w_arr
    wt_name = f"{name}_wt"
    graph.add_node(wt_name, "permute", (w_name,), {"dims": (1, 0)})
    x_node = graph.node(x_name)
    in_shape = x_node.type.shape if x_node.type is not None else ()
    out_features = w_arr.shape[0]
    out_shape = (*in_shape[:-1], out_features) if in_shape else (out_features,)
    graph.add_node(
        name, "matmul", (x_name, wt_name), {}, TensorType.contiguous(out_shape, "float32")
    )
    return name, out_shape
