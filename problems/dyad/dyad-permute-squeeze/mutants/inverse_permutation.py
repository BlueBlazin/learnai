# BUG: permute sends axis k of the input to position dims[k] of the result, which is the inverse of the permutation asked for; the two agree for every swap of two axes.
# ruff: noqa: F821
class Tensor:
    def permute(self, *dims):
        dims = _unpack(dims)
        if len(dims) != self.ndim:
            raise RuntimeError(
                "permute(): number of dimensions in the tensor input does not match the length "
                f"of the desired ordering of dimensions i.e. input.dim() = {self.ndim} is not "
                f"equal to len(dims) = {len(dims)}"
            )
        dims = [_normalize_dim(d, self.ndim) for d in dims]
        if len(set(dims)) != len(dims):
            raise RuntimeError("permute(): duplicate dims are not allowed.")
        shape, strides = [0] * self.ndim, [0] * self.ndim
        for k, d in enumerate(dims):
            shape[d], strides[d] = self.shape[k], self._strides[k]
        return self._make_view(shape, strides, self._offset)
