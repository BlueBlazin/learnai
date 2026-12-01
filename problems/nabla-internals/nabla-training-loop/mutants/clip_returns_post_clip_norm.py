# BUG: returns the post-clip norm instead of the pre-clip total norm.
# ruff: noqa: F821


def clip_grad_norm_(parameters, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = 0.0
    for g in grads:
        total_sq += (g.data * g.data).sum().item()
    total_norm = math.sqrt(total_sq)
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for g in grads:
            g.data.mul_(clip_coef)
        return total_norm * clip_coef
    return total_norm
