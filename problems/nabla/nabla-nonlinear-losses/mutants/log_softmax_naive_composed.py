# BUG: log_softmax is composed as log(exp(x - max) / sum(exp(x - max))), underflowing sharp logits to log(0) = -inf and nan gradients.
# ruff: noqa: F821


def log_softmax(x, dim=-1):
    norm_dim = _normalize_reduce_dims(dim, x.ndim)[0] if x.ndim else 0
    m = x.data.amax(dim=norm_dim, keepdim=True)
    shifted = (x.data - m).exp()
    probs = shifted / shifted.sum(dim=norm_dim, keepdim=True)
    out_data = probs.log()
    if _grad_enabled and x.requires_grad:
        node = LogSoftmaxBackward(x, norm_dim)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)
