# BUG: masked_fill passes a value tensor of any shape on to where, which broadcasts it, so a 1-d value fills each column with its own number where PyTorch raises RuntimeError for a value tensor that is not 0-d.
# ruff: noqa: F821
class Tensor:
    def masked_fill(self, mask, value):
        if mask.dtype is not bool:
            raise RuntimeError(f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}")
        if not isinstance(value, Tensor):
            value = tensor(value, dtype=self.dtype, device=self._storage.device)
        elif value.dtype is not self.dtype:
            value = tensor(value.tolist(), dtype=self.dtype, device=self._storage.device)
        return where(mask, value, self)
