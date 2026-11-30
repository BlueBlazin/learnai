# BUG: the last axis is walked with range(start, stop, stride), which Python refuses when the stride is 0.
def strided_positions(view):
    _, offset, shape, strides = view
    if 0 in shape:
        return
    if not shape:
        yield offset
        return
    *outer_shape, n = shape
    *outer_strides, step = strides
    index = [0] * len(outer_shape)
    row = offset
    while True:
        yield from range(row, row + n * step, step)
        for d in reversed(range(len(outer_shape))):
            index[d] += 1
            row += outer_strides[d]
            if index[d] < outer_shape[d]:
                break
            index[d] = 0
            row -= outer_strides[d] * outer_shape[d]
        else:
            return
