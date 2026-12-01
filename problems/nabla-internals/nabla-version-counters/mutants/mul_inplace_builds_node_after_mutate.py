# BUG: Tensor.mul_ builds MulBackward after self.data.mul_, missing stale version on self-aliasing y.mul_(y).
# ruff: noqa: F821


class Tensor:
    def mul_(self, other):
        _check_inplace(self)
        other_t = _ensure_tensor(other, self)
        need_grad = _grad_enabled and (self.requires_grad or other_t.requires_grad)
        old_edge = _make_edge(self) if need_grad else None
        old_meta = InputMetadata(self.shape, self.dtype, self.device)
        old_snapshot = Tensor(self.data.clone(), requires_grad=False) if need_grad else None
        self.data.mul_(other_t.data)
        if need_grad:
            node = MulBackward(old_snapshot, other_t)
            node.next_edges = (old_edge, _make_edge(other_t))
            node.input_metadata = (old_meta, InputMetadata(other_t.shape, other_t.dtype, other_t.device))
            self.grad_fn = node
            self.output_nr = 0
            self.requires_grad = True
        return self
