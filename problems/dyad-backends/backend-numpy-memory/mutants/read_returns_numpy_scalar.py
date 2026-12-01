# BUG: read returns a NumPy scalar instead of a native Python float, int, or bool.


class NumpyDevice:
    def read(self, buffer, position):
        return buffer[position]
