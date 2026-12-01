# BUG: allocate and upload store float32 values in float64 buffers, skipping float32 rounding.
# ruff: noqa: F821
import numpy as np

import dyad as dd


class NumpyDevice:
    def allocate(self, n, dtype):
        np_dt = np.float64 if dtype is dd.float32 else _NP_DTYPE[dtype]
        return np.zeros(n, dtype=np_dt)

    def upload(self, values, dtype):
        np_dt = np.float64 if dtype is dd.float32 else _NP_DTYPE[dtype]
        cast = dtype.python_type
        with np.errstate(over="ignore"):
            return np.array([cast(v) for v in values], dtype=np_dt)
