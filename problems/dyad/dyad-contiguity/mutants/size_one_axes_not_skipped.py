# BUG: is_contiguous compares the stride of every axis, also of an axis of size 1, whose stride is never used.
class Tensor:
    def is_contiguous(self):
        if self.numel() == 0:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self._strides)):
            if stride != expected:
                return False
            expected *= size
        return True
