# BUG: argmax and argmin accept a bool tensor, where PyTorch refuses it (only max(dim) and min(dim) take bool).
# ruff: noqa: F821
def _check_arg_reduce(name, t, dim):
    if dim is not None and not _is_int(dim):
        raise TypeError(f"{name}(): argument 'dim' must be int, not {type(dim).__name__}")
