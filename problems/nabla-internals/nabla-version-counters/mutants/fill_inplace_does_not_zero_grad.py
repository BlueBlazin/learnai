# BUG: FillBackward forwards the incoming gradient instead of zeroing it.


class FillBackward:
    def apply(self, grad):
        return (grad,)
