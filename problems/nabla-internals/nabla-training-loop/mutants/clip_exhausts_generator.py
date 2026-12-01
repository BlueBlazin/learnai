# BUG: iterates parameters twice without materializing a list, exhausting generators before scaling.
# ruff: noqa: F821


def clip_grad_norm_(parameters, max_norm, eps=1e-6):
    max_norm = float(max_norm)
    if max_norm < 0.0:
        raise ValueError(f"max_norm must be non-negative, got {max_norm}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    total_sq = 0.0
    found = False
    for p in parameters:
        if p.grad is not None:
            found = True
            total_sq += (p.grad.data * p.grad.data).sum().item()
    if not found:
        return 0.0
    total_norm = math.sqrt(total_sq)
    clip_coef = max_norm / (total_norm + eps)
    if clip_coef < 1.0:
        for p in parameters:
            if p.grad is not None:
                p.grad.data.mul_(clip_coef)
    return total_norm
