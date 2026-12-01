# BUG: upload rounds floats to the nearest int64 instead of truncating toward zero.
# ruff: noqa: F821
import numpy as np

import dyad as dd


class NumpyDevice:
    def upload(self, values, dtype):
        if dtype is dd.int64:
            return np.array([round(v) for v in values], dtype=np.int64)
        cast = dtype.python_type
        with np.errstate(over="ignore"):
            return np.array([cast(v) for v in values], dtype=_NP_DTYPE[dtype])
