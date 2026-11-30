# BUG: the kernel reads a as if it were contiguous from its offset (strides (n * m, m, 1)), so a transposed, stepped, or expanded left operand gives the product of other cells.
# ruff: noqa: F821
class PythonDevice:
    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for batch in range(batches):
            a0 = a.offset + batch * n * m
            b0 = b.offset + batch * b.strides[0]
            d0 = dst.offset + batch * dst.strides[0]
            for i in range(n):
                for j in range(p):
                    value = 0
                    for k in range(m):
                        value += x[a0 + i * m + k] * y[b0 + k * b.strides[1] + j * b.strides[2]]
                    position = d0 + i * dst.strides[1] + j * dst.strides[2]
                    try:
                        out[position] = value
                    except OverflowError:
                        out[position] = _wrap_int64(value)
