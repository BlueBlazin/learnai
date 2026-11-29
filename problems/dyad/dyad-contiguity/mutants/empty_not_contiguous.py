# BUG: is_contiguous has no test for a tensor with no elements, so an empty tensor with unusual strides is reported as not contiguous.
class Tensor:
    def is_contiguous(self):
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self._strides)):
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True
