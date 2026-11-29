# BUG: copy writes consecutive cells from the offset of dst and ignores the strides of dst.
# ruff: noqa: F821
class PythonDevice:
    def copy(self, dst, src):
        out, data = dst.buffer, src.buffer
        cast = _PYTHON_TYPE[out.typecode]
        for k, ps in enumerate(strided_positions(src)):
            out[dst.offset + k] = cast(data[ps])
