# BUG: `_version` is a constant 0 on the tensor and is not read from the storage.
class Tensor:
    @property
    def _version(self):
        return 0
