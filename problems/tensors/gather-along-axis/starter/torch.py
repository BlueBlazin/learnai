import torch


def token_scores(logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The score of one chosen token at every position.

    logits: float32, shape (B, T, V).
    ids: int64, shape (B, T), with 0 <= ids[b, t] < V.
    Returns float32, shape (B, T), with out[b, t] = logits[b, t, ids[b, t]].
    """
    # Subgoal 1: give ids a trailing size-1 axis so it matches logits's 3D rank.
    # Subgoal 2: gather along axis 2, then drop only axis 2 with squeeze(2).
    raise NotImplementedError


def take_columns(values: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """K entries from every row, each row with its own choice.

    values: float32, shape (B, V).
    idx: int64, shape (B, K), with 0 <= idx[b, k] < V.
    Returns float32, shape (B, K), with out[b, k] = values[b, idx[b, k]].
    """
    # Subgoal 1: gather from values along axis 1 using the 2D idx tensor directly.
    raise NotImplementedError


def reorder_steps(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Reorder the steps of every row by that row's own permutation.

    x: float32, shape (B, T, D).
    perm: int64, shape (B, T); every row is a permutation of 0 .. T - 1.
    Returns float32, shape (B, T, D), with out[b, t] = x[b, perm[b, t]].
    """
    raise NotImplementedError
