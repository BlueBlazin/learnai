# BUG: the index tensor is built on the default device instead of the device of the tensor.
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        flags = (self != 0)._storage.tolist()
        every_index = itertools.product(*map(range, self.shape))
        rows = [list(index) for index, flag in zip(every_index, flags) if flag]
        flat = [i for index in rows for i in index]
        return Tensor(Storage(_find_device(None), int64, values=flat), (len(rows), self.ndim))
