# BUG: the constructor tests the truth of `values`, so an empty list is taken for no values and `Storage(device, dtype, size=3, values=[])` allocates 3 zeros.
class Storage:
    def __init__(self, device, dtype, size=0, values=None):
        self.device = device
        self.dtype = dtype
        if values:
            self.size = len(values)
            self.buffer = device.upload(values, dtype)
        else:
            self.size = size
            self.buffer = device.allocate(size, dtype)
        self._version = 0
