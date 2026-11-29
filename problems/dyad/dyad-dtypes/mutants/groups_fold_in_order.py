# BUG: the operands are folded pairwise from left to right, each step by the two-operand rule, so the result depends on their order.
# ruff: noqa: F821
def result_type(*operands):
    def pair(a, b):
        # a and b are (dtype, group): group 0 has axes, 1 is 0-d, 2 is a Python scalar.
        (da, ga), (db, gb) = a, b
        if ga == gb:
            return _promote(da, db), ga
        (dh, gh), (dl, _) = sorted((a, b), key=lambda x: x[1])
        return (dl if dl.category > dh.category else dh), gh

    items = [
        (x.dtype, 0 if x.ndim > 0 else 1) if isinstance(x, Tensor) else (_scalar_dtype(x), 2)
        for x in operands
    ]
    result = items[0]
    for item in items[1:]:
        result = pair(result, item)
    return result[0]
