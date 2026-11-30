# BUG: the arguments of where are in the wrong order, so the value goes where the mask is False.
# ruff: noqa: F821
class Tensor:
    def masked_fill(self, mask, value):
        if mask.dtype is not bool:
            raise RuntimeError(f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}")
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "masked_fill only supports a 0-dimensional value tensor, but got tensor "
                    f"with {value.ndim} dimension(s)."
                )
            value = value.item()
        _check_number(value, self.dtype)
        value = tensor(value, dtype=self.dtype, device=self._storage.device)
        return where(mask, self, value)
