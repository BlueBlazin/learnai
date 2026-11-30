# BUG: argmax and argmin accept a bool tensor, where PyTorch refuses it (only max(dim) and min(dim) take bool).
def _check_arg_reduce(t, dim):
    if dim is not None and not isinstance(dim, int):
        raise TypeError("argmax(): argument 'dim' must be int")
