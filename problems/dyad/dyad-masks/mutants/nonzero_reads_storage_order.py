# BUG: nonzero walks the whole storage in storage order and reports those positions as indices: right for a tensor that owns a contiguous storage, wrong for any view.
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        flags = self._storage.tolist()
        every_index = itertools.product(*map(range, self.shape))
        rows = [index for index, flag in zip(every_index, flags) if flag]
        flat = [i for index in rows for i in index]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (len(rows), self.ndim))
