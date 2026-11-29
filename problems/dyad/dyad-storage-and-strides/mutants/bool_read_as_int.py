# BUG: read and download return what the array holds, so an element of a bool tensor comes back as the int 0 or 1 instead of a Python bool.
class PythonDevice:
    def download(self, buffer):
        return list(buffer)

    def read(self, buffer, position):
        return buffer[position]
