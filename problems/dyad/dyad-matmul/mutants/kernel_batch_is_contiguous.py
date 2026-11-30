# BUG: the kernel finds the matrix of batch t at offset + t * n * m (and t * m * p), the layout of a contiguous operand, and not at offset + t * strides[0]; an expanded operand, whose batch stride is 0, is read past its one matrix.
# ruff: noqa: F821
class PythonDevice:
    def matmul(self, dst, a, b):
        batches, n, m = a.shape
        p = b.shape[2]
        out, x, y = dst.buffer, a.buffer, b.buffer
        for batch in range(batches):
            a0 = a.offset + batch * n * m
            b0 = b.offset + batch * m * p
            d0 = dst.offset + batch * dst.strides[0]
            for i in range(n):
                for j in range(p):
                    value = 0
                    for k in range(m):
                        value += x[a0 + i * a.strides[1] + k * a.strides[2]] * y[b0 + k * b.strides[1] + j * b.strides[2]]
                    position = d0 + i * dst.strides[1] + j * dst.strides[2]
                    try:
                        out[position] = value
                    except OverflowError:
                        out[position] = _wrap_int64(value)
