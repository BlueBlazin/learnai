# BUG: Tensor.squeeze returns a non-grad tensor instead of attaching ViewBackward.


class Tensor:
    def squeeze(self, dim=None):
        return Tensor(self.data.squeeze(dim), requires_grad=False)
