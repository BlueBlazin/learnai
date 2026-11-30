# BUG: Storage.__init__ skips the device.supports(dtype) check, allowing a device to store an unsupported dtype.


class Storage:
    def __init__(self, device, dtype, size=0, values=None):
        self.device = device
        self.dtype = dtype
        self.size = size if values is None else len(values)
        if values is None:
            self.buffer = device.allocate(size, dtype)
        else:
            self.buffer = device.upload(values, dtype)
        self._version = 0
