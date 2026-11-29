# BUG: permute moves the elements: it returns a new contiguous tensor with its own storage instead of a view.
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
        view = self._make_view(
            [self.shape[d] for d in dims], [self._strides[d] for d in dims], self._offset
        )
        return tensor(view.tolist(), dtype=self.dtype) if view.numel() else view
