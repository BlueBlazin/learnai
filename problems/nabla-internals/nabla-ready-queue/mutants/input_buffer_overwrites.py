# BUG: InputBuffer.add overwrites the slot instead of summing incoming gradients at fan-out.


class InputBuffer:
    def add(self, slot, grad):
        if grad is None:
            return
        self.slots[slot] = grad
