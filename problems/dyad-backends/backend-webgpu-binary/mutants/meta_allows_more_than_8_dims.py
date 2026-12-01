# BUG: _pack_strided_meta omits the len(shape) > _MAX_DIMS check.
# ruff: noqa: F821


def _pack_strided_meta(shape, views):
    if not shape:
        ndim, size, norm_shape = 1, 1, (1,)
        norm_strides = [(0,) for _ in views]
    else:
        ndim, size, norm_shape = len(shape), math.prod(shape), shape[:_MAX_DIMS]
        norm_strides = [v.strides[:_MAX_DIMS] for v in views]

    def pad(xs):
        return list(xs) + [0] * (_MAX_DIMS - len(xs))

    words = [ndim, size]
    words.extend(v.offset for v in views)
    words.extend(pad(norm_shape))
    for st in norm_strides:
        words.extend(pad(st))
    return struct.pack(f"<{len(words)}I", *words)
