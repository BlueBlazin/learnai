# BUG: the index along dim is found on the host: the elements come back with tolist() and a Python loop scans them, so the device is asked for every element and no kernel does the work.
# ruff: noqa: F821
import math


def _arg_reduce(op, t, dim, keepdim):
    if dim is None:
        if t.numel() == 0:
            raise IndexError("Expected reduction dim to be specified for input.numel() == 0.")
        flat = _arg_reduce(op, t.reshape(-1), 0, False)
        return Tensor(flat._storage, (1,) * t.ndim) if keepdim else flat
    if t.ndim == 0:
        _normalize_dim(dim, 0)
        return zeros((), dtype=int64, device=t._storage.device)
    dim = _normalize_dim(dim, t.ndim)
    length = t.shape[dim]
    if length == 0:
        raise IndexError("Expected reduction dim to have non-zero size.")
    others = [d for d in range(t.ndim) if d != dim]
    rows = t.permute(*others, dim).reshape(-1, length).tolist()

    def better(a, b):
        if isinstance(b, float) and math.isnan(b):
            return False
        if isinstance(a, float) and math.isnan(a):
            return True
        return a > b if op == "maximum" else a < b

    found = []
    for row in rows:
        at = 0
        for i, value in enumerate(row):
            if better(value, row[at]):
                at = i
        found.append(at)
    shape = [1 if d == dim else n for d, n in enumerate(t.shape) if keepdim or d != dim]
    return Tensor(Storage(t._storage.device, int64, values=found), shape)
