# BUG: float() returns a float64 tensor unchanged, so its values are never rounded to float32.
# ruff: noqa: F821
class Tensor:
    def float(self):
        return self if self.dtype.is_floating_point else self.to(float32)
