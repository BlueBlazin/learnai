# BUG: nonzero downloads the whole storage once for every element of the tensor: no single-element read, and as many downloads as elements where one is enough.
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        flags = self != 0
        rows = []
        for position, index in enumerate(itertools.product(*map(range, self.shape))):
            if flags._storage.tolist()[position]:
                rows.append(index)
        flat = [i for index in rows for i in index]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (len(rows), self.ndim))
