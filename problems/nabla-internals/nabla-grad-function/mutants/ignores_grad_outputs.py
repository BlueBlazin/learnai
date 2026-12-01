# BUG: grad ignores grad_outputs and always seeds every output with ones_like(out).
# ruff: noqa: F821


def grad(
    outputs,
    inputs,
    grad_outputs=None,
    retain_graph=None,
    create_graph=False,
    allow_unused=False,
):
    out_tuple = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
    in_tuple = (inputs,) if isinstance(inputs, Tensor) else tuple(inputs)
    for i, out in enumerate(out_tuple):
        if not isinstance(out, Tensor) or not out.requires_grad:
            raise RuntimeError(
                f"element {i} of tensors does not require grad and does not have a grad_fn"
            )
    for inp in in_tuple:
        if not isinstance(inp, Tensor) or not inp.requires_grad:
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    seed_list = [ones_like(out) for out in out_tuple]
    if retain_graph is None:
        retain_graph = bool(create_graph)
    captured = Engine.backward(
        out_tuple,
        seed_list,
        retain_graph=retain_graph,
        create_graph=create_graph,
        inputs=in_tuple,
        accumulate_grad=False,
    )
    results = []
    for idx in range(len(in_tuple)):
        if idx in captured:
            results.append(captured[idx])
        elif allow_unused:
            results.append(None)
        else:
            raise RuntimeError("unused input; set allow_unused=True")
    return tuple(results)
