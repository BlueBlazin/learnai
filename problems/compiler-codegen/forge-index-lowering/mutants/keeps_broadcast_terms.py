# BUG: lower_index_expr emits * 0u terms instead of dropping stride-0 broadcast axes.
# ruff: noqa: F821


def lower_index_expr(view: ViewDescriptor, linear_var: str = "idx") -> str:
    if view.numel <= 1 or not view.shape:
        return f"{view.offset}u"
    if view.is_contiguous():
        return linear_var if view.offset == 0 else f"({view.offset}u + {linear_var})"

    c = view.coalesce_axes()
    if c.is_contiguous():
        return linear_var if c.offset == 0 else f"({c.offset}u + {linear_var})"

    ndim = len(c.shape)
    tails = [1] * ndim
    running = 1
    for d in range(ndim - 1, -1, -1):
        tails[d] = running
        running *= c.shape[d]

    heads = [1] * ndim
    running = 1
    for d in range(ndim):
        heads[d] = running
        running *= c.shape[d]

    terms: list[str] = []
    if c.offset != 0:
        terms.append(f"{c.offset}u")

    for d in range(ndim):
        size = c.shape[d]
        stride = c.strides[d]
        if size <= 1:
            continue
        head = heads[d]
        tail = tails[d]
        if head == 1 and tail == 1:
            coord = linear_var
        elif head == 1:
            coord = f"({linear_var} / {tail}u)"
        elif tail == 1:
            coord = f"({linear_var} % {size}u)"
        else:
            coord = f"(({linear_var} / {tail}u) % {size}u)"
        terms.append(coord if stride == 1 else f"({coord} * {stride}u)")

    return " + ".join(terms) if terms else "0u"
