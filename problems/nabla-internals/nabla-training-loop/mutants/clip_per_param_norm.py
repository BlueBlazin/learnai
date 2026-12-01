# BUG: clips each parameter's gradient by its own L2 norm instead of the global L2 norm.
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
        sq = (g.data * g.data).sum().item()
        total_sq += sq
        g_norm = math.sqrt(sq)
        coef = max_norm / (g_norm + eps)
        if coef < 1.0:
            g.data.mul_(coef)
    return math.sqrt(total_sq)
