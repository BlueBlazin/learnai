# BUG: coalesce_axes checks the merge condition only on views[0], ignoring broadcast or transposed strides in other operands.
# ruff: noqa: F821


def coalesce_axes(views):
    shape = views[0].shape
    if 0 in shape:
        return tuple(views)
    kept = [d for d, size in enumerate(shape) if size != 1]
    if not kept:
        return tuple(dd.View(v.buffer, v.offset, (), ()) for v in views)
    c_shape = [shape[d] for d in kept]
    c_strides = [[v.strides[d] for d in kept] for v in views]
    d = len(c_shape) - 2
    while d >= 0:
        next_size = c_shape[d + 1]
        if c_strides[0][d] == next_size * c_strides[0][d + 1]:
            c_shape[d] *= next_size
            c_shape.pop(d + 1)
            for st in c_strides:
                st[d] = st[d + 1]
                st.pop(d + 1)
        d -= 1
    final_shape = tuple(c_shape)
    return tuple(
        dd.View(v.buffer, v.offset, final_shape, tuple(st))
        for v, st in zip(views, c_strides)
    )
