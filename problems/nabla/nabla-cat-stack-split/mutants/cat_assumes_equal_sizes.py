# BUG: CatBackward splits grad into equal-size pieces instead of the saved per-input sizes, failing on unequal concatenated tensors.
# ruff: noqa: F821


class CatBackward(Node):
    def apply(self, grad):
        n = len(self.sizes)
        chunk_size = max(1, grad.shape[self.dim] // n)
        return grad.split(chunk_size, dim=self.dim)
