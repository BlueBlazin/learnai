# BUG: Tensor.detach preserves requires_grad and grad_fn instead of severing the computation graph.


class Tensor:
    def detach(self):
        view = self.data.as_strided(self.data.shape, self.data.stride(), self.data.storage_offset())
        return Tensor(
            view,
            requires_grad=self.requires_grad,
            grad_fn=self.grad_fn,
            output_nr=self.output_nr,
        )
