# BUG: logical_not is computed as `self == 0`: the values are right, and it is a binary kernel call with an uploaded zero where one unary call is specified.
class Tensor:
    def logical_not(self):
        return self == 0
