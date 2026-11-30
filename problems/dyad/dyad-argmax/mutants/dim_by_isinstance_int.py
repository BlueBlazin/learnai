# BUG: argmax and argmin test their dim with isinstance(dim, int), so `x.argmax(True)` reduces along axis 1 where PyTorch raises TypeError, and a 0-d int64 tensor as dim is refused.
def _check_arg_reduce(name, t, dim):
    if dim is not None and not isinstance(dim, int):
        raise TypeError(f"{name}(): argument 'dim' must be int, not {type(dim).__name__}")
    if t.dtype is bool:
        raise NotImplementedError(f"{name}(): does not support bool input")
