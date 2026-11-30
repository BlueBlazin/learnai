# BUG: the fill value is not cast to the dtype of the tensor, so the result is promoted: an int64 tensor filled with 2.7 comes back as float32.
# ruff: noqa: F821
class Tensor:
    def masked_fill(self, mask, value):
        if mask.dtype is not bool:
            raise RuntimeError(
                f"masked_fill only supports boolean masks, but got dtype {mask.dtype.name}"
            )
        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise RuntimeError(
                    "masked_fill only supports a 0-dimensional value tensor, but got tensor "
                    f"with {value.ndim} dimension(s)."
                )
            value = value.item()
        return where(mask, value, self)
