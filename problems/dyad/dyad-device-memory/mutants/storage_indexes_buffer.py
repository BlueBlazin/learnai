# BUG: Storage.tolist iterates over the buffer itself instead of asking the device to download it, which works only while a buffer is a Python sequence.
class Storage:
    def tolist(self):
        return [self.dtype.python_type(value) for value in self.buffer]
