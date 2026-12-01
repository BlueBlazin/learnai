# BUG: hvp forgets create_graph=True on the first grad() call.
# ruff: noqa: F821


def hvp(func, x, v):
    if x.shape != v.shape:
        raise RuntimeError(f"x and v must have the same shape, got {x.shape} and {v.shape}")
    x_var = Tensor(x.data.clone(), requires_grad=True)
    v_const = Tensor(v.data.clone(), requires_grad=False)
    y = func(x_var)
    (g,) = grad(y, x_var, create_graph=False)
    (hv,) = grad((g * v_const).sum(), x_var)
    return g.detach(), hv.detach()
