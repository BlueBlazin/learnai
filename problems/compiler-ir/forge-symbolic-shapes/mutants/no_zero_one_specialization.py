# BUG: ShapeEnv.bind_dim makes 0 and 1 symbolic instead of specializing them to concrete ints with == 0 / == 1 guards.
# ruff: noqa: F821


class ShapeEnv:
    def bind_dim(self, name: str, val: int) -> int | SymDim:
        if val < 0:
            raise ShapeError(f"negative dimension {val} for {name!r}")
        self.hints[name] = int(val)
        self._add_guard(name, ">=", 0)
        return SymDim(symbol=name, coeff=1, const=0)
