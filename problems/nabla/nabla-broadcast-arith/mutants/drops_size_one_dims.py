# BUG: sum_to_size reduces with keepdim=False and skips reshaping size-1 axes back to shape.
# ruff: noqa: F821


def sum_to_size(t, shape):
    shape = tuple(shape)
    if t.shape == shape:
        return t
    lead = t.ndim - len(shape)
    if lead < 0:
        raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    reduce_dims = list(range(lead))
    for i, (s_target, s_cur) in enumerate(zip(shape, t.shape[lead:])):
        if s_target == 1 and s_cur != 1:
            reduce_dims.append(lead + i)
        elif s_target != s_cur:
            raise RuntimeError(f"size {list(shape)} is not expandable to size {list(t.shape)}")
    out_data = t.data
    if reduce_dims:
        out_data = out_data.sum(dim=tuple(reduce_dims), keepdim=False)
    if _grad_enabled and t.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=SumToSizeBackward(t))
    return Tensor(out_data, requires_grad=False)
