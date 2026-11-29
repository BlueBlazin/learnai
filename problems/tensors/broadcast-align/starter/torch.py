import torch


def relative_positions(T: int) -> torch.Tensor:
    """The table of position differences.

    T: a Python int, T >= 1.
    Returns an integer tensor of shape (T, T) with out[i, j] = i - j.
    """
    # Subgoal 1: build the 1D index tensor [0, 1, ..., T - 1] with torch.arange.
    # Subgoal 2: reshape it into a column (T, 1) and a row (1, T), then subtract.
    raise NotImplementedError


def scale_rows(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Multiply each row of the batch by its own factor.

    x: float32, shape (B, T, D).
    s: float32, shape (B,).
    Returns float32, shape (B, T, D), with out[b, t, d] = x[b, t, d] * s[b].
    """
    # Subgoal 1: add trailing size-1 axes to s so it lines up with (B, T, D), then multiply.
    raise NotImplementedError


def pairwise_sq_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Squared distances between every point of a and every point of b.

    a: float32, shape (N, D).
    b: float32, shape (M, D).
    Returns float32, shape (N, M), with out[n, m] = sum over d of (a[n, d] - b[m, d]) ** 2.
    """
    raise NotImplementedError
