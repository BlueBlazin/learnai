# BUG: _make_edge creates a fresh AccumulateGrad every time instead of caching on _grad_accumulator.
# ruff: noqa: F821
def _make_edge(t):
    if not isinstance(t, Tensor) or not t.requires_grad:
        return Edge(None, 0)
    if t.is_leaf:
        return Edge(AccumulateGrad(t), 0)
    return Edge(t.grad_fn, t.output_nr)
