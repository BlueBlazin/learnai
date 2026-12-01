# BUG: DualTensor.relu uses >= 0 instead of > 0, giving tangent 1 at x == 0.
# ruff: noqa: F821


class DualTensor:
    def relu(self):
        mask = Tensor((self.primal.data >= 0).to(self.primal.dtype), requires_grad=False)
        return DualTensor(self.primal.relu(), self.tangent * mask)
