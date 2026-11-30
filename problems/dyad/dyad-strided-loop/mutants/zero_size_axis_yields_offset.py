# BUG: strided_positions does not test for a size of 0, so a view with no elements yields its offset and more.
def strided_positions(view):
    _, offset, shape, strides = view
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
