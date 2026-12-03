# BUG: _lower_fx_softmax skips subtracting the maximum before exp, overflowing to NaN on large logits.
# ruff: noqa: F821


def _lower_fx_softmax(
    graph: Graph,
    name: str,
    x_name: str,
    x_shape: tuple[int, ...],
    dim: int,
) -> tuple[str, tuple[int, ...]]:
    ndim = len(x_shape)
    norm_dim = dim if dim >= 0 else ndim + dim
    red_shape = tuple(1 if i == norm_dim else d for i, d in enumerate(x_shape))
    exp_name = f"{name}_exp"
    sum_name = f"{name}_sum"
    graph.add_node(
        exp_name, "exp", (x_name,), {}, TensorType.contiguous(x_shape, "float32")
    )
    graph.add_node(
        sum_name,
        "sum",
        (exp_name,),
        {"dim": norm_dim, "keepdim": True},
        TensorType.contiguous(red_shape, "float32"),
    )
    graph.add_node(
        name, "div", (exp_name, sum_name), {}, TensorType.contiguous(x_shape, "float32")
    )
    return name, x_shape
