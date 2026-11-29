# BUG: on a carry the odometer takes back the stride of the axis that overflowed times the size of the axis it carries into, not times its own size.
def strided_positions(view):
    _, offset, shape, strides = view
    if 0 in shape:
        return
    index = [0] * len(shape)
    position = offset
    while True:
        yield position
        for d in reversed(range(len(shape))):
            index[d] += 1
            position += strides[d]
            if index[d] < shape[d]:
                break
            index[d] = 0
            position -= strides[d] * shape[d - 1]
        else:
            return
