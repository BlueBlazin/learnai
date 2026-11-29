# BUG: an old axis of size 1 is compared by its stride like any other axis, so it ends a chunk that PyTorch continues.
# ruff: noqa: F821
import math


def _view_strides(old_shape, old_strides, new_shape):
    if math.prod(old_shape) == 0:
        same = tuple(old_shape) == tuple(new_shape)
        return tuple(old_strides) if same else _contiguous_strides(new_shape)
    if not old_shape:
        return (1,) * len(new_shape)
    new_strides = [0] * len(new_shape)
    v = len(new_shape) - 1
    base = old_strides[-1]
    chunk_numel = view_numel = 1
    for d in range(len(old_shape) - 1, -1, -1):
        chunk_numel *= old_shape[d]
        chunk_ends = d == 0 or old_strides[d - 1] != chunk_numel * base
        if chunk_ends:
            while v >= 0 and (view_numel < chunk_numel or new_shape[v] == 1):
                new_strides[v] = view_numel * base
                view_numel *= new_shape[v]
                v -= 1
            if view_numel != chunk_numel:
                return None
            if d > 0:
                base = old_strides[d - 1]
                chunk_numel = view_numel = 1
    return tuple(new_strides) if v == -1 else None
