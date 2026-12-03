# BUG: is_contiguous checks stride == expected even on size-1 axes, falsely rejecting views with arbitrary size-1 strides.


class ViewDescriptor:
    def is_contiguous(self) -> bool:
        if self.numel == 0:
            return True
        expected = 1
        for size, stride in zip(reversed(self.shape), reversed(self.strides)):
            if stride != expected:
                return False
            expected *= size
        return True
