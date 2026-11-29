import torch


def fill_masked(scores: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """scores, with -inf at every entry that is not kept.

    scores: float32, shape (B, V). An entry that is not kept may be inf, -inf, or NaN.
    keep: bool, shape (B, V).
    Returns float32, shape (B, V): scores[b, v] where keep[b, v], and -inf elsewhere.
    """
    # Subgoal 1: select from scores where keep is True using torch.where (no arithmetic on dropped entries).
    # Subgoal 2: use exact float("-inf") wherever keep is False.
    raise NotImplementedError


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The mean of the kept steps of every row.

    x: float32, shape (B, T, D). A step that is not kept may hold inf, -inf, or NaN.
    mask: bool, shape (B, T); mask[b, t] says whether step t of row b is kept.
    Returns float32, shape (B, D): the sum of the kept steps of row b divided by their
    number. A row that keeps no step returns zeros.
    """
    # Subgoal 1: align mask to (B, T, 1), zero out dropped steps with where, and divide row sums by clamped counts.
    raise NotImplementedError


def masked_max(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The largest kept value of every feature of every row.

    x: float32, shape (B, T, D). A step that is not kept may hold inf, -inf, or NaN.
    mask: bool, shape (B, T); mask[b, t] says whether step t of row b is kept.
    Returns float32, shape (B, D): the max over the kept steps of row b. A row that
    keeps no step returns -inf in every feature.
    """
    raise NotImplementedError
