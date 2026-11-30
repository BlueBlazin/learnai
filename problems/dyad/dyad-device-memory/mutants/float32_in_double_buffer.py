# BUG: every float buffer is an array of doubles, so a float32 element keeps its float64 value and 0.1 reads back as 0.1.
import array


class PythonDevice:
    def allocate(self, n, dtype):
        typecode = "d" if dtype.category == 2 else dtype.typecode
        return array.array(typecode, bytes(n * array.array(typecode).itemsize))

    def upload(self, values, dtype):
        typecode = "d" if dtype.category == 2 else dtype.typecode
        return array.array(typecode, map(dtype.python_type, values))
