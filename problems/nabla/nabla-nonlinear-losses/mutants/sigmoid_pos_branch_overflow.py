# BUG: sigmoid evaluates exp(x) / (1 + exp(x)), producing inf / inf = nan on large positive inputs such as 1000.0.
# ruff: noqa: F821


def sigmoid(x):
    ex = x.data.exp()
    out_data = ex / (1.0 + ex)
    if _grad_enabled and x.requires_grad:
        node = SigmoidBackward(x)
        out = Tensor(out_data, requires_grad=True, grad_fn=node)
        node.save_for_backward(out)
        return out
    return Tensor(out_data, requires_grad=False)
