# BUG: matmul attaches MatmulBackward only when both a.requires_grad and b.requires_grad are True, dropping gradients when only one operand requires grad.
# ruff: noqa: F821


def matmul(a, b):
    if not isinstance(a, Tensor) or not isinstance(b, Tensor):
        raise TypeError("matmul expects Tensor arguments")
    out_data = dd.matmul(a.data, b.data)
    if _grad_enabled and a.requires_grad and b.requires_grad:
        return Tensor(out_data, requires_grad=True, grad_fn=MatmulBackward(a, b))
    return Tensor(out_data, requires_grad=False)
