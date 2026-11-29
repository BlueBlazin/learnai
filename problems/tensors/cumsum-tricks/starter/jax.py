import jax
import jax.numpy as jnp


def exclusive_cumsum(x: jax.Array) -> jax.Array:
    """The sum of the entries before each position, along the last axis.

    x: float32, with 1 to 3 axes.
    Returns float32 of the same shape as x, with out[..., i] = x[..., 0] + ... +
    x[..., i - 1]. out[..., 0] is 0.
    """
    # 1. Compute the inclusive cumulative sum along the last axis.
    # 2. Build a leading-zero slice matching x's rank with size 1 on the last axis.
    # 3. Concatenate the leading zero with all but the final entry of the inclusive sum.
    raise NotImplementedError


def first_true(mask: jax.Array) -> jax.Array:
    """The index of the first true entry of every row.

    mask: bool, shape (B, T).
    Returns an integer tensor, shape (B,): the smallest t with mask[b, t] true, and T
    for a row with no true entry.
    """
    # Count how many positions in each row still have an inclusive True count of 0.
    raise NotImplementedError


def through_first_eos(ids: jax.Array, eos: int) -> jax.Array:
    """The mask of each row up to and including its first eos token.

    ids: int32, shape (B, T).
    eos: the id of the end-of-sequence token, a Python int.
    Returns bool, shape (B, T): true at the positions up to and including the first
    position where ids[b, t] == eos, false after it. A row without eos is all true.
    """
    raise NotImplementedError
