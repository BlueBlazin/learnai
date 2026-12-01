# BUG: Parameter defaults to requires_grad=False instead of True.
# ruff: noqa: F821


class Parameter(Tensor):
    def __init__(self, data, requires_grad=False):
        raw = data.data if isinstance(data, Tensor) else data
        super().__init__(raw, requires_grad=requires_grad)
