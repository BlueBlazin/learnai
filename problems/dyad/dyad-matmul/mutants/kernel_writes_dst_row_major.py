# BUG: the kernel writes the result in row-major order from the offset of dst and ignores its strides, so a destination with another layout gets its values in the wrong cells and cells outside it are overwritten.
# ruff: noqa: F821
class PythonDevice:
    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for batch in range(batches):
            a0 = a.offset + batch * a.strides[0]
            b0 = b.offset + batch * b.strides[0]
            d0 = dst.offset + batch * n * p
            for i in range(n):
                for j in range(p):
                    value = 0
                    for k in range(m):
                        value += x[a0 + i * a.strides[1] + k * a.strides[2]] * y[b0 + k * b.strides[1] + j * b.strides[2]]
                    position = d0 + i * p + j
                    try:
                        out[position] = value
                    except OverflowError:
                        out[position] = _wrap_int64(value)
