# BUG: clone reads every element through tolist() and uploads the list, instead of one call of the device's copy kernel.
# ruff: noqa: F821
class Tensor:
    def clone(self):
        flat = []

        def collect(value):
            if isinstance(value, list):
                for child in value:
                    collect(child)
            else:
                flat.append(value)

        collect(self.tolist())
        storage = Storage(self._storage.device, self.dtype, values=flat)
        return Tensor(storage, self.shape)
