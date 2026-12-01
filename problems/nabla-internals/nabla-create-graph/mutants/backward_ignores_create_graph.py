# BUG: Tensor.backward ignores create_graph=True and always passes create_graph=False.
# ruff: noqa: F821


class Tensor:
    def backward(self, gradient=None, retain_graph=None, create_graph=False):
        if not self.requires_grad:
            raise RuntimeError(
                "element 0 of tensors does not require grad and does not have a grad_fn"
            )
        if gradient is None:
            if self.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            gradient = ones_like(self)
        else:
            if not isinstance(gradient, Tensor):
                raise TypeError(f"gradient must be a Tensor, got {type(gradient).__name__}")
            if gradient.shape != self.shape:
                raise RuntimeError(
                    f"Mismatch in shape: grad_output has a shape of {list(gradient.shape)} "
                    f"and output has a shape of {list(self.shape)}."
                )
        if retain_graph is None:
            retain_graph = bool(create_graph)
        Engine.backward(
            [self],
            [gradient],
            retain_graph=retain_graph,
            create_graph=False,
        )
