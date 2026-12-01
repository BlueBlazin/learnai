In `Tensor.__getitem__`, unwrap any `nabla.Tensor` inside `index` with `_unwrap_index(index)` before indexing `self.data`, then use `_is_basic_index(raw_index)` to choose between `SliceBackward(self, raw_index)` and `IndexBackward(self, raw_index)`. Remember to attach a node only when `_grad_enabled and self.requires_grad`.

---

For both `SliceBackward.apply` and `IndexBackward.apply`, the provided helper `_scatter_index_add_dd(self.input_shape, self.raw_index, grad.data, grad.dtype, grad.device)` already handles basic slicing (including `None`, `...`, negative indices, and steps) as well as repeated integer tensors, boolean masks, and mixed slice-plus-tensor indices with accumulation.

---

In `GatherBackward`, normalize negative `dim` in `Tensor.gather` before constructing the node, allocate a zero `dd.Tensor` of `self.input_shape` with `grad.dtype` and `grad.device`, and accumulate `grad.data` with `scatter_add_` (never plain `scatter_`, which overwrites duplicate indices).

---

Because the scatter helpers return raw `dd.Tensor`s, wire higher-order differentiation explicitly before returning from `apply`: attach `_IndexScatterBackward(grad, self.raw_index)` in `SliceBackward` and `IndexBackward`, and `_ScatterAddBackward(grad, self.dim, self.index_data)` in `GatherBackward`, only when both `_grad_enabled` and `grad.requires_grad` are true.
