# BUG: masked_fill writes the value into the cells of the tensor it was called on and returns that tensor, as masked_fill_ would.
# ruff: noqa: F821
class Tensor:
    def masked_fill(self, mask, value):
        if mask.dtype is not bool:
            raise RuntimeError(f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}")
        if isinstance(value, Tensor):
            value = value.item()
        device = self._storage.device
        value = tensor(value, dtype=self.dtype, device=device)
        if broadcast_shapes(self.shape, mask.shape) != self.shape:
            return where(mask, value, self)
        mask, value = mask.expand(self.shape), value.expand(self.shape)
        device.where(self._operand(), mask._operand(), value._operand(), self._operand())
        return self
