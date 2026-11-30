# BUG: `__index__` converts any one-element tensor, so a float tensor is silently truncated to an integer where PyTorch raises TypeError.
class Tensor:
    def __index__(self):
        if self.numel() != 1:
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return int(self.item())
