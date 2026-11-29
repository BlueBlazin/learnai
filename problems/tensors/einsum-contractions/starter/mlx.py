import mlx.core as mx


def attention_scores(q: mx.array, k: mx.array) -> mx.array:
    """The dot product of every query with every key of the same batch row and head.

    q: float32, shape (B, H, T, D).
    k: float32, shape (B, H, S, D).
    Returns float32, shape (B, H, T, S), with
    out[b, h, t, s] = sum over d of q[b, h, t, d] * k[b, h, s, d].
    """
    # 1. Name the axes of q ("bhtd") and k ("bhsd") so b, h pair and d is shared.
    # 2. Contract over d into output order "bhts" (via mx.einsum or swapaxes + @).
    raise NotImplementedError


def bilinear(x: mx.array, w: mx.array, y: mx.array) -> mx.array:
    """The bilinear form x[b] @ w @ y[b] for every row b.

    x: float32, shape (B, D).
    w: float32, shape (D, E).
    y: float32, shape (B, E).
    Returns float32, shape (B,), with
    out[b] = sum over d and e of x[b, d] * w[d, e] * y[b, e].
    """
    # Pair x and y on batch axis b while contracting both d and e.
    raise NotImplementedError


def per_head_project(x: mx.array, w: mx.array) -> mx.array:
    """Multiply the vectors of head h by that head's own matrix w[h].

    x: float32, shape (B, H, T, D).
    w: float32, shape (H, D, E).
    Returns float32, shape (B, H, T, E), with
    out[b, h, t, e] = sum over d of x[b, h, t, d] * w[h, d, e].
    """
    raise NotImplementedError
