# BUG: nonzero reads the tensor with tolist(), one device read per element, where one download is specified.
# ruff: noqa: F821
import itertools


class Tensor:
    def nonzero(self):
        def flatten(value):
            if isinstance(value, list):
                return [x for child in value for x in flatten(child)]
            return [value]

        flags = [x != 0 for x in flatten(self.tolist())]
        every_index = itertools.product(*map(range, self.shape))
        rows = [index for index, flag in zip(every_index, flags) if flag]
        flat = [i for index in rows for i in index]
        storage = Storage(self._storage.device, int64, values=flat)
        return Tensor(storage, (len(rows), self.ndim))
