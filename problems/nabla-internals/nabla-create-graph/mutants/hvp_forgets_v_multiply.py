# BUG: hvp differentiates g.sum() instead of (g * v).sum(), returning Hessian row sums instead of H @ v.
# ruff: noqa: F821


def hvp(func, x, v):
    if x.shape != v.shape:
        raise RuntimeError(f"x and v must have the same shape, got {x.shape} and {v.shape}")
    x_var = Tensor(x.data.clone(), requires_grad=True)
    y = func(x_var)
    (g,) = grad(y, x_var, create_graph=True)
    (hv,) = grad(g.sum(), x_var)
    return g.detach(), hv.detach()
