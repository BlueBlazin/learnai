# BUG: stores params iterable without materializing list(params), exhausting generators on zero_grad().


class Optimizer:
    def __init__(self, params):
        self.params = params
