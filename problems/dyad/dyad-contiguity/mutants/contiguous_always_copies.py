# BUG: contiguous() clones every tensor, also one that is already contiguous.
class Tensor:
    def contiguous(self):
        return self.clone()
