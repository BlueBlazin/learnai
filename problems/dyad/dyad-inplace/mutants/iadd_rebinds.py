# BUG: __iadd__ returns self + other, a new tensor, so `x += y` rebinds the name and every view of the old x keeps the old values.
class Tensor:
    def __iadd__(self, other):
        return self + other
