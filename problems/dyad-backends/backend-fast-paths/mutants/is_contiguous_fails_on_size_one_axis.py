# BUG: is_contiguous fails to skip size-1 axes, returning False for contiguous views with arbitrary size-1 strides.
def is_contiguous(view):
    _, _, shape, strides = view
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if stride != expected:
            return False
        expected *= size
    return True
