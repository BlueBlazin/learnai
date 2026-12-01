# BUG: grad returns a bare Tensor instead of a 1-tuple when inputs is a single Tensor.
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
    single_in = isinstance(inputs, Tensor)
    in_tuple = (inputs,) if single_in else tuple(inputs)
    for i, out in enumerate(out_tuple):
        if not isinstance(out, Tensor) or not out.requires_grad:
            raise RuntimeError(
                f"element {i} of tensors does not require grad and does not have a grad_fn"
            )
    for inp in in_tuple:
        if not isinstance(inp, Tensor) or not inp.requires_grad:
            raise RuntimeError("One of the differentiated Tensors does not require grad")
    if grad_outputs is None:
        seed_list = []
        for out in out_tuple:
            if out.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            seed_list.append(ones_like(out))
    else:
        g_tuple = (grad_outputs,) if isinstance(grad_outputs, Tensor) else tuple(grad_outputs)
        if len(g_tuple) != len(out_tuple):
            raise RuntimeError(f"got {len(g_tuple)} grad_outputs for {len(out_tuple)} outputs")
        seed_list = []
        for out, g in zip(out_tuple, g_tuple):
            if g is None:
                if out.numel() != 1:
                    raise RuntimeError("grad can be implicitly created only for scalar outputs")
                seed_list.append(ones_like(out))
            else:
                if g.shape != out.shape:
                    raise RuntimeError("Mismatch in shape")
                seed_list.append(g)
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
    return results[0] if single_in else tuple(results)
