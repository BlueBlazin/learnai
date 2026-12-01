# BUG: _pack_strided_meta packs ndim=0 and size=0 for 0-D shapes instead of normalizing to (1,).
# ruff: noqa: F821


def _pack_strided_meta(shape, views):
    if len(shape) > _MAX_DIMS:
        raise ValueError(f"webgpu supports at most {_MAX_DIMS} dimensions, got {len(shape)}")
    ndim = len(shape)
    size = math.prod(shape) if shape else 0

    def pad(xs):
        return list(xs) + [0] * (_MAX_DIMS - len(xs))

    words = [ndim, size]
    words.extend(v.offset for v in views)
    words.extend(pad(shape))
    for v in views:
        words.extend(pad(v.strides))
    return struct.pack(f"<{len(words)}I", *words)
