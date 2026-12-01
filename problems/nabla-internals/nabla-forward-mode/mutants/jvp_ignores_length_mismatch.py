# BUG: jvp silently zips mismatched primal and tangent tuple lengths instead of raising ValueError.
# ruff: noqa: F821


def jvp(func, primals, tangents):
    single = isinstance(primals, Tensor)
    p_tuple = (primals,) if single else tuple(primals)
    t_tuple = (tangents,) if isinstance(tangents, Tensor) else tuple(tangents)
    duals = tuple(DualTensor(p, t) for p, t in zip(p_tuple, t_tuple))
    out = func(duals[0]) if single else func(*duals)
    if isinstance(out, DualTensor):
        return out.primal, out.tangent
    if isinstance(out, tuple):
        return tuple(o.primal for o in out), tuple(o.tangent for o in out)
    raise TypeError(f"jvp expected func to return DualTensor or tuple, got {type(out).__name__}")
