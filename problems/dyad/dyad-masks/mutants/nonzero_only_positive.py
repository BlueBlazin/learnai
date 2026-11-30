# BUG: nonzero tests `> 0`, so negative elements and nan are left out.
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        flags = (self > 0)._storage.tolist()
        every_index = itertools.product(*map(range, self.shape))
        rows = [index for index, flag in zip(every_index, flags) if flag]
        flat = [i for index in rows for i in index]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (len(rows), self.ndim))
