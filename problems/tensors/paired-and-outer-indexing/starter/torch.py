import torch


def pick_pairs(x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """One entry per (row, column) pair.

    x: float32, shape (H, W).
    rows, cols: integer, shape (N,), with 0 <= rows[n] < H and 0 <= cols[n] < W.
    Returns float32, shape (N,), with out[n] = x[rows[n], cols[n]].
    """
    # Subgoal 1: note that rows and cols both have shape (N,), so indexing pairs them element by element.
    # Subgoal 2: index axis 0 with rows and axis 1 with cols in a single lookup.
    raise NotImplementedError


def pick_block(x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """The block where the chosen rows cross the chosen columns.

    x: float32, shape (H, W).
    rows: integer, shape (R,), with 0 <= rows[r] < H.
    cols: integer, shape (C,), with 0 <= cols[c] < W.
    Returns float32, shape (R, C), with out[r, c] = x[rows[r], cols[c]].
    """
    # Subgoal 1: reshape rows to (R, 1) and cols to (1, C) so their broadcast shape is (R, C).
    raise NotImplementedError


def pick_per_row(x: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """K steps from every row of a batch, each row with its own choice.

    x: float32, shape (B, T, D).
    cols: integer, shape (B, K), with 0 <= cols[b, k] < T.
    Returns float32, shape (B, K, D), with out[b, k] = x[b, cols[b, k]].
    """
    raise NotImplementedError
