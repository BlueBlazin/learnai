# BUG: lower_index_expr fails to collapse contiguous views and emits division and modulo.
# ruff: noqa: F821


def lower_index_expr(view: ViewDescriptor, linear_var: str = "idx") -> str:
    if view.numel <= 1 or not view.shape:
        return f"{view.offset}u"

    ndim = len(view.shape)
    tails = [1] * ndim
    running = 1
    for d in range(ndim - 1, -1, -1):
        tails[d] = running
        running *= view.shape[d]

    terms: list[str] = []
    if view.offset != 0:
        terms.append(f"{view.offset}u")
    for d in range(ndim):
        size = view.shape[d]
        stride = view.strides[d]
        if size <= 1 or stride == 0:
            continue
        coord = f"(({linear_var} / {tails[d]}u) % {size}u)"
        terms.append(coord if stride == 1 else f"({coord} * {stride}u)")
    return " + ".join(terms) if terms else "0u"
