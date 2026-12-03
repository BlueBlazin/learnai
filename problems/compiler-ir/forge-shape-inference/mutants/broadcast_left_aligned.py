# BUG: broadcast_shapes pads shorter shapes on the right (left-aligned) instead of on the left (right-aligned).
# ruff: noqa: F821


def broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    pa = a + (1,) * (n - len(a))
    pb = b + (1,) * (n - len(b))
    out: list[int] = []
    for da, db in zip(pa, pb):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ShapeError(f"cannot broadcast shapes {a} and {b}")
    return tuple(out)
