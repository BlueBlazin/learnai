# BUG: embedding_forward skips dtype and bounds validation on tokens, allowing negative indices to wrap around.
import numpy as np


def embedding_forward(tokens, E):
    E_arr = np.asarray(E, dtype=np.float64)
    if E_arr.ndim != 2:
        raise ValueError(f"E must be 2-D (vocab, D), got {E_arr.shape}")
    t = np.asarray(tokens, dtype=np.int64)
    out = E_arr[t]
    return out, (t, E_arr.shape)
