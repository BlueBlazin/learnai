# BUG: Tensor.transpose forgets to record PermuteBackward and returns a non-grad tensor.


class Tensor:
    def transpose(self, dim0, dim1):
        out_data = self.data.transpose(dim0, dim1)
        return Tensor(out_data, requires_grad=False)
