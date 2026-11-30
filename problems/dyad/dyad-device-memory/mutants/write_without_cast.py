# BUG: write stores the value as it is given, with no cast, so a float written to an int64 or a bool buffer is refused by the array.
class PythonDevice:
    def write(self, buffer, position, value):
        buffer[position] = value
