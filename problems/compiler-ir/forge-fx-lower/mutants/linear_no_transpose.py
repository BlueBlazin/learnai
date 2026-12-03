# BUG: _lower_fx_linear passes weight directly to matmul without transposing (out_features, in_features) to (in_features, out_features).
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
    x_node = graph.node(x_name)
    in_shape = x_node.type.shape if x_node.type is not None else ()
    out_features = w_arr.shape[0]
    out_shape = (*in_shape[:-1], out_features) if in_shape else (out_features,)
    mm_name = f"{name}_mm" if module.bias is not None else name
    graph.add_node(
        mm_name, "matmul", (x_name, w_name), {}, TensorType.contiguous(out_shape, "float32")
    )
    if module.bias is None:
        return mm_name, out_shape
    b_name = f"{target}.bias"
    b_arr = np.ascontiguousarray(module.bias.detach().cpu().numpy().astype(np.float32))
    if b_name not in graph:
        graph.add_input(b_name, shape=b_arr.shape, dtype="float32", is_weight=True)
        weights[b_name] = b_arr
    graph.add_node(
        name, "add", (mm_name, b_name), {}, TensorType.contiguous(out_shape, "float32")
    )
    return name, out_shape
