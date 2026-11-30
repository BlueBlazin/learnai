# BUG: `size` is always the argument, also when values are given, so a storage of three values reports the default size 0.
class Storage:
    def __init__(self, device, dtype, size=0, values=None):
        self.device = device
        self.dtype = dtype
        self.size = size
        if values is None:
            self.buffer = device.allocate(size, dtype)
        else:
            self.buffer = device.upload(values, dtype)
        self._version = 0
