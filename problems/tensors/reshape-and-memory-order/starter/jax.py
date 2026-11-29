import jax
import jax.numpy as jnp


def group_columns(w: jax.Array, g: int) -> jax.Array:
    """Cut the columns of a matrix into consecutive groups of g.

    w: float32, shape (R, C).
    g: a Python int that divides C.
    Returns float32, shape (R, C // g, g), with out[r, k, i] = w[r, k * g + i].
    """
    # Subgoal 1: read the row and column counts (R, C) from w.shape.
    # Subgoal 2: split the column axis into (C // g, g) with reshape.
    raise NotImplementedError


def interleave(a: jax.Array, b: jax.Array) -> jax.Array:
    """Alternate the entries of a and b along the last axis.

    a, b: float32, the same shape (..., n), with 1 to 3 axes.
    Returns float32, shape (..., 2 * n), with out[..., 2 * i] = a[..., i] and
    out[..., 2 * i + 1] = b[..., i].
    """
    # Subgoal 1: stack a and b on a new last axis of size 2, then merge the last two axes.
    raise NotImplementedError


def patchify(x: jax.Array, p: int) -> jax.Array:
    """Cut each image into p-by-p patches and flatten every patch.

    x: float32, shape (B, H, W).
    p: a Python int that divides H and W.
    Returns float32, shape (B, (H // p) * (W // p), p * p). Patches are in row-major
    order (left to right, then top to bottom), and each patch is flattened row-major:
    out[b, i * (W // p) + j, u * p + v] = x[b, i * p + u, j * p + v].
    """
    raise NotImplementedError
