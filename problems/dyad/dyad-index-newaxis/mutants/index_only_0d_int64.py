# BUG: `__index__` accepts a 0-d int64 tensor only, so a one-element tensor with axes and a bool tensor raise TypeError where PyTorch returns the element: `x[dd.tensor([1]):]` fails.
# ruff: noqa: F821
class Tensor:
    def __index__(self):
        if self.ndim != 0 or self.dtype is not int64:
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return int(self.item())
