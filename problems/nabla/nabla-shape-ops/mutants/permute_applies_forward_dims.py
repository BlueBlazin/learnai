# BUG: PermuteBackward applies the forward permutation dims instead of its inverse (fails on 3-D cyclic permutations).
# ruff: noqa: F821


class PermuteBackward(Node):
    def __init__(self, x, dims):
        super().__init__(
            next_edges=(_make_edge(x),),
            input_metadata=(InputMetadata(x.shape, x.dtype, x.device),),
        )
        self.inv_dims = tuple(dims)

    def apply(self, grad):
        return (grad.permute(self.inv_dims),)
