# BUG: FastNumpyDevice delegates every kernel straight to super() (plain NumpyDevice), getting no speedup.
class FastNumpyDevice:
    def fill(self, dst, value):
        super().fill(dst, value)

    def copy(self, dst, src):
        super().copy(dst, src)

    def unary(self, op, dst, src):
        super().unary(op, dst, src)

    def binary(self, op, dst, a, b):
        super().binary(op, dst, a, b)

    def where(self, dst, condition, a, b):
        super().where(dst, condition, a, b)

    def reduce(self, op, dst, src):
        super().reduce(op, dst, src)

    def matmul(self, dst, a, b):
        super().matmul(dst, a, b)
