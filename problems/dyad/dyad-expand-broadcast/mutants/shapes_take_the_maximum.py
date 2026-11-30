# BUG: the result size of an axis is the larger of the two sizes, so a size of 1 beside a size of 0 gives 1 instead of 0.
def broadcast_shapes(*shapes):
    shapes = [(shape,) if isinstance(shape, int) else tuple(shape) for shape in shapes]
    result = []
    for shape in shapes:
        ndim = max(len(result), len(shape))
        ours = [1] * (ndim - len(result)) + result
        theirs = [1] * (ndim - len(shape)) + list(shape)
        for i in range(ndim - 1, -1, -1):
            a, b = ours[i], theirs[i]
            if a == 1 and b < 0:
                raise ValueError("Attempting to broadcast a dimension with negative length!")
            if a != b and a != 1 and b != 1:
                raise RuntimeError(
                    f"The size of tensor a ({a}) must match the size of tensor b ({b}) at "
                    f"non-singleton dimension {i}"
                )
        result = [max(a, b) for a, b in zip(ours, theirs)]
    return tuple(result)
