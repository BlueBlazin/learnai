# BUG: _expand_reduced_grad skips re-inserting size-1 axes when keepdim=False, causing naive right-aligned expand.
def _expand_reduced_grad(grad, input_shape, dims, keepdim):
    return grad.expand(input_shape)
