# BUG: Tensor.__getitem__ drops grad_fn on basic slices, returning requires_grad=False instead of attaching SliceBackward.
# ruff: noqa: F821


class Tensor:
    def __getitem__(self, index):
        raw_index = _unwrap_index(index)
        out_data = self.data[raw_index]
        if _grad_enabled and self.requires_grad and not _is_basic_index(raw_index):
            return Tensor(out_data, requires_grad=True, grad_fn=IndexBackward(self, raw_index))
        return Tensor(out_data, requires_grad=False)
