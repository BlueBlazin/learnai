# BUG: upload rounds a float to the nearest integer for an int64 buffer, so 1.7 is stored as 2; a cast truncates toward zero.
# ruff: noqa: F821
import array


class PythonDevice:
    def upload(self, values, dtype):
        cast = round if dtype is int64 else dtype.python_type
        return array.array(dtype.typecode, map(cast, values))
