# BUG: nonzero returns one row per axis, shape (ndim, count), instead of one row per nonzero element, shape (count, ndim).
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        flags = (self != 0)._storage.tolist()
        every_index = itertools.product(*map(range, self.shape))
        rows = [index for index, flag in zip(every_index, flags) if flag]
        flat = [index[d] for d in range(self.ndim) for index in rows]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (self.ndim, len(rows)))
