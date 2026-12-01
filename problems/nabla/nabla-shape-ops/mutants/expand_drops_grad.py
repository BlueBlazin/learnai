# BUG: Tensor.expand forgets to attach ExpandBackward and returns a non-grad tensor.


class Tensor:
    def expand(self, *sizes):
        return Tensor(self.data.expand(*sizes), requires_grad=False)
