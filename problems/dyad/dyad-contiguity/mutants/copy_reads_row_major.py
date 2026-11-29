# BUG: copy reads the source as consecutive cells from its offset and ignores the strides of src.
# ruff: noqa: F821
class PythonDevice:
    def copy(self, dst, src):
        out, data = dst.buffer, src.buffer
        cast = _PYTHON_TYPE[out.typecode]
        for k, po in enumerate(strided_positions(dst)):
            out[po] = cast(data[src.offset + k])
