# BUG: is_contiguous also requires offset 0, so a contiguous slice such as x[1:] is reported as not contiguous and gets copied.
class Tensor:
    def is_contiguous(self):
        if self.numel() == 0:
            return True
        if self._offset != 0:
            return False
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self._strides)):
            if size == 1:
                continue
            if stride != expected:
                return False
            expected *= size
        return True
