# BUG: Tensor.__init__ allows requires_grad=True on non-floating-point tensors instead of raising RuntimeError.
# ruff: noqa: F821
class Tensor:
    def __init__(self, data, requires_grad=False, grad_fn=None, output_nr=0):
        if not isinstance(data, dd.Tensor):
            raise TypeError(f"Tensor data must be a dyad.Tensor, got {type(data).__name__}")
        if grad_fn is not None:
            requires_grad = True
        self.data = data
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self.grad_fn = grad_fn
        self.output_nr = output_nr
        self._grad_accumulator = None
        self._retains_grad = False
