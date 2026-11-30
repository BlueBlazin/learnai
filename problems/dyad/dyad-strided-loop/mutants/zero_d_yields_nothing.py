# BUG: a view with no axes is treated as a view with no elements, so a 0-d view yields nothing where it has one element, at its offset.
def strided_positions(view):
    _, offset, shape, strides = view
    if 0 in shape or not shape:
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
            position -= strides[d] * shape[d]
        else:
            return
