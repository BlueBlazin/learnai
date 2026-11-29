# BUG: broadcast_tensors expands each tensor against the first one only, not to the shape that all of them broadcast to.
# ruff: noqa: F821
def broadcast_tensors(*tensors):
    return tuple(t.expand(broadcast_shapes(tensors[0].shape, t.shape)) for t in tensors)
