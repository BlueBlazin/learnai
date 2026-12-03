# BUG: check_guards assumes runtime_shapes is already a flat {symbol: int} map and fails to expand tensor shape tuples.
# ruff: noqa: F821


def check_guards(
    guards: list[Guard],
    runtime_shapes: dict[str, int] | dict[str, tuple[int, ...]],
) -> bool:
    bindings: dict[str, int] = {
        k: int(v) for k, v in runtime_shapes.items() if isinstance(v, int)
    }
    return all(g.check(bindings) for g in guards)
