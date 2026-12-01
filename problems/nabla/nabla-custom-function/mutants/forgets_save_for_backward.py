# BUG: FunctionContext.save_for_backward does not store tensors on the backing node, leaving saved_tensors empty.


class FunctionContext:
    def save_for_backward(self, *tensors):
        pass
