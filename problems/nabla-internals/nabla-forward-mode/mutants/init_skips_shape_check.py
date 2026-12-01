# BUG: DualTensor.__init__ skips checking that primal.shape matches tangent.shape.
# ruff: noqa: F821


class DualTensor:
    def __init__(self, primal, tangent):
        if not isinstance(primal, Tensor) or not isinstance(tangent, Tensor):
            raise TypeError("DualTensor primal and tangent must be nabla.Tensor instances")
        self.primal = primal
        self.tangent = tangent
