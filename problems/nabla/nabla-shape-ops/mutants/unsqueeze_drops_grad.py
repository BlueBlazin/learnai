# BUG: Tensor.unsqueeze forgets to attach ViewBackward and returns a non-grad tensor.


class Tensor:
    def unsqueeze(self, dim):
        return Tensor(self.data.unsqueeze(dim), requires_grad=False)
