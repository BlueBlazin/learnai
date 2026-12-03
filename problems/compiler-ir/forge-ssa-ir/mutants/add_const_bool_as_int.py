# BUG: add_const checks int before bool during dtype inference, storing Python bool constants as int64.
# ruff: noqa: F821
from typing import Any

import numpy as np


class Graph:
    def add_const(
        self,
        name: str,
        value: Any,
        dtype: str | None = None,
    ) -> Node:
        if name in self.nodes:
            raise GraphError(f"duplicate node name {name!r}")
        if dtype is None:
            if isinstance(value, (int, np.integer)):
                dtype = "int64"
            elif isinstance(value, (bool, np.bool_)):
                dtype = "bool"
            elif isinstance(value, np.ndarray):
                if value.dtype == np.bool_:
                    dtype = "bool"
                elif np.issubdtype(value.dtype, np.integer):
                    dtype = "int64"
                else:
                    dtype = "float32"
            else:
                dtype = "float32"
        if dtype not in DTYPE_TO_NP:
            raise GraphError(f"unknown dtype {dtype!r}")
        arr = np.ascontiguousarray(np.asarray(value, dtype=DTYPE_TO_NP[dtype]))
        ttype = TensorType.contiguous(arr.shape, dtype)
        node = Node(name=name, op="const", inputs=(), attrs={"value": arr}, type=ttype)
        self.nodes[name] = node
        return node
