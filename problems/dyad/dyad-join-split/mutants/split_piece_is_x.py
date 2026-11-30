# BUG: when one piece covers the whole axis, split returns x itself in the tuple and not a new view of it.
# ruff: noqa: F821
class Tensor:
    def split(self, split_size, dim=0):
        if self.ndim == 0:
            raise RuntimeError("split expects at least a 1-dimensional tensor")
        dim = _normalize_dim(dim, self.ndim)
        length = self.shape[dim]
        if _is_int(split_size):
            size = operator.index(split_size)
            if size < 0 or (size == 0 and length > 0):
                raise RuntimeError(
                    "split_size can only be 0 if dimension size is 0, but got dimension size "
                    f"of {length}"
                )
            sizes = [min(size, length - start) for start in range(0, length, max(size, 1))]
            sizes = sizes or [0]
        elif isinstance(split_size, (list, tuple)):
            sizes = []
            for size in split_size:
                if not _is_int(size):
                    raise TypeError(
                        "split(): argument 'split_size' must be int or tuple of ints, not "
                        f"{type(size).__name__}"
                    )
                sizes.append(operator.index(size))
            if any(size < 0 for size in sizes):
                raise RuntimeError(
                    "split_with_sizes expects split_sizes have only non-negative entries, but "
                    f"got split_sizes={sizes}"
                )
            if sum(sizes) != length:
                raise RuntimeError(
                    f"split_with_sizes expects split_sizes to sum exactly to {length} (input "
                    f"tensor's size at dimension {dim}), but got split_sizes={sizes}"
                )
        else:
            raise TypeError(
                "split(): argument 'split_size' must be int or tuple of ints, not "
                f"{type(split_size).__name__}"
            )
        if len(sizes) == 1:
            return (self,)
        pieces, start = [], 0
        for size in sizes:
            pieces.append(self[(slice(None),) * dim + (slice(start, start + size),)])
            start += size
        return tuple(pieces)
