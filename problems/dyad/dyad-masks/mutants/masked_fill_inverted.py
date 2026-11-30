# BUG: the arguments of where are in the wrong order, so the value goes where the mask is False.
# ruff: noqa: F821
class Tensor:
    def masked_fill(self, mask, value):
        if mask.dtype is not bool:
            raise RuntimeError(f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}")
        if isinstance(value, Tensor):
            value = value.item()
        value = tensor(value, dtype=self.dtype, device=self._storage.device)
        return where(mask, self, value)
