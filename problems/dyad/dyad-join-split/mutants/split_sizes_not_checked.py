# BUG: split with a list does not check that the sizes sum to the size of the axis, so sizes that fall short return pieces that leave the end of the axis out.
# ruff: noqa: F821
class Tensor:
    def split(self, split_size_or_sections, dim=0):
        if self.ndim == 0:
            raise RuntimeError("split expects at least a 1-dimensional tensor")
        dim = _normalize_dim(dim, self.ndim)
        length = self.shape[dim]
        if isinstance(split_size_or_sections, int):
            size = split_size_or_sections
            if size < 0 or (size == 0 and length > 0):
                raise RuntimeError("split_size can only be 0 if dimension size is 0")
            sizes = [min(size, length - start) for start in range(0, length, max(size, 1))]
            sizes = sizes or [0]
        else:
            sizes = list(split_size_or_sections)
        pieces, start = [], 0
        for size in sizes:
            pieces.append(self[(slice(None),) * dim + (slice(start, start + size),)])
            start += size
        return tuple(pieces)
