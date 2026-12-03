# BUG: SymDim.__add__ silently keeps self.symbol instead of raising ShapeError when adding two distinct symbolic dims.
# ruff: noqa: F821


class SymDim:
    def __add__(self, other: int | SymDim) -> SymDim:
        if isinstance(other, int):
            return SymDim(self.symbol, self.coeff, self.const + other)
        if self.is_concrete:
            return SymDim(other.symbol, other.coeff, self.const + other.const)
        if other.is_concrete:
            return SymDim(self.symbol, self.coeff, self.const + other.const)
        new_coeff = self.coeff + other.coeff
        if new_coeff == 0:
            return SymDim.concrete(self.const + other.const)
        return SymDim(self.symbol, new_coeff, self.const + other.const)
