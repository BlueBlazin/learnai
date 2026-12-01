# BUG: Tensor.backward accepts non-scalar outputs without a gradient argument instead of raising RuntimeError.
# ruff: noqa: F821
class Tensor:
    def backward(self, gradient=None, retain_graph=None, create_graph=False):
        if not self.requires_grad:
            raise RuntimeError(
                "element 0 of tensors does not require grad and does not have a grad_fn"
            )
        if gradient is None:
            gradient = ones_like(self)
        else:
            if not isinstance(gradient, Tensor):
                raise TypeError(f"gradient must be a Tensor, got {type(gradient).__name__}")
            if gradient.shape != self.shape:
                raise RuntimeError("shape mismatch")
        if retain_graph is None:
            retain_graph = bool(create_graph)
        Engine.backward([self], [gradient], retain_graph=retain_graph, create_graph=create_graph)
