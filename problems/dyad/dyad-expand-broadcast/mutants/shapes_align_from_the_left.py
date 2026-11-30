# BUG: broadcast_shapes pads the shorter shape with 1s on the right, so shapes align from the left.
def broadcast_shapes(*shapes):
    shapes = [(shape,) if isinstance(shape, int) else tuple(shape) for shape in shapes]
    result = []
    for shape in shapes:
        ndim = max(len(result), len(shape))
        ours = result + [1] * (ndim - len(result))
        theirs = list(shape) + [1] * (ndim - len(shape))
        for i in range(ndim - 1, -1, -1):
            a, b = ours[i], theirs[i]
            if a == 1 and b < 0:
                raise ValueError("Attempting to broadcast a dimension with negative length!")
            if a != b and a != 1 and b != 1:
                raise RuntimeError(
                    f"The size of tensor a ({a}) must match the size of tensor b ({b}) at "
                    f"non-singleton dimension {i}"
                )
        result = [b if a == 1 else a for a, b in zip(ours, theirs)]
    return tuple(result)
