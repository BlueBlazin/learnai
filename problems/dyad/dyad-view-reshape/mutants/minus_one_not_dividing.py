# BUG: -1 is replaced by numel // product also when the product does not divide numel, so view(5, -1) of 24 elements is not refused for its shape.
def _infer_size(shape, numel):
    shape = list(shape)
    known, unknown = 1, None
    for i, n in enumerate(shape):
        if n == -1:
            if unknown is not None:
                raise RuntimeError("only one dimension can be inferred")
            unknown = i
        elif n < 0:
            raise RuntimeError(f"invalid shape dimension {n} at index {i} of shape {shape}")
        else:
            known *= n
    if unknown is None:
        if known == numel:
            return tuple(shape)
    elif known == 0:
        raise RuntimeError(
            f"cannot reshape tensor of 0 elements into shape {shape} because the unspecified "
            "dimension size -1 can be any value and is ambiguous"
        )
    else:
        shape[unknown] = numel // known
        return tuple(shape)
    raise RuntimeError(f"shape '{shape}' is invalid for input of size {numel}")
