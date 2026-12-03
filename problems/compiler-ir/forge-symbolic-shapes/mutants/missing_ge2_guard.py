# BUG: ShapeEnv.bind_dim omits the name >= 2 guard for symbolic dimensions, allowing runtime size 1 or 0 to pass guards.
# ruff: noqa: F821


class ShapeEnv:
    def bind_dim(self, name: str, val: int) -> int | SymDim:
        if val < 0:
            raise ShapeError(f"negative dimension {val} for {name!r}")
        self.hints[name] = int(val)
        if val == 0:
            self._add_guard(name, "==", 0)
            return 0
        if val == 1:
            self._add_guard(name, "==", 1)
            return 1
        return SymDim(symbol=name, coeff=1, const=0)
