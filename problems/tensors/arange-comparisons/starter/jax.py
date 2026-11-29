import jax
import jax.numpy as jnp


def length_mask(lengths: jax.Array, T: int, side: str) -> jax.Array:
    """The mask of real tokens in a padded batch.

    lengths: int32, shape (B,), with 0 <= lengths[b] <= T: the real tokens of row b.
    T: the padded length, a positive Python int.
    side: "right" (padding after the real tokens) or "left" (padding before them).
    Returns bool, shape (B, T). Row b has lengths[b] true entries: the first ones for
    "right", the last ones for "left".
    """
    # 1. Build column positions of shape (1, T) and row lengths of shape (B, 1).
    # 2. Compare positions against lengths for "right" or against (T - lengths) for "left".
    # 3. Return the resulting (B, T) boolean mask.
    raise NotImplementedError


def band_mask(T: int, w: int) -> jax.Array:
    """The causal window of width w.

    T: the number of positions, a positive Python int.
    w: the window width, a positive Python int; it may be larger than T.
    Returns bool, shape (T, T), with out[i, j] true when 0 <= i - j < w.
    """
    # Build the (T, T) offset grid (i - j) and combine two parenthesized bounds with &.
    raise NotImplementedError


def same_segment(seg: jax.Array) -> jax.Array:
    """Which pairs of positions are in the same segment.

    seg: int32, shape (T,): a segment id per position, any non-negative integers.
    Returns bool, shape (T, T), with out[i, j] true when seg[i] == seg[j].
    """
    raise NotImplementedError
