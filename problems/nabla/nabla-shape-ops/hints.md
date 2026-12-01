For `ViewBackward` and `ExpandBackward`, check which existing differentiable `nabla` operations already undo a reshape or a broadcast expansion. Saving only `x.shape` (never `x` itself) avoids retaining tensor data in the graph and keeps `apply` differentiable under `_grad_enabled = True`.

---

For `PermuteBackward`, trace where each original axis lands: if `dims` says output axis `new_axis` came from input axis `old_axis = dims[new_axis]`, then to send gradients from output axes back to input axes, input axis `old_axis` must pull from output axis `new_axis`. Build that inverse tuple once in `__init__` and check it on a 3-D cyclic permutation like `(2, 0, 1)`.

---

In `Tensor.permute`, accept both unpacked arguments (`x.permute(2, 0, 1)`) and a single tuple or list (`x.permute((2, 0, 1))`), and normalize negative axes modulo `self.ndim` before constructing `PermuteBackward`. For `Tensor.transpose`, normalize both axis indices and construct the swapped permutation list to delegate to `self.permute` (handling 0-D tensors separately).

---

For `view`, `reshape`, `squeeze`, and `unsqueeze`, delegate the forward computation directly to the matching method on `self.data` so `dyad` enforces contiguity checks (`view` raises `RuntimeError` on non-contiguous incompatible shapes while `reshape` copies) and axis validation, then wrap `out_data` with `ViewBackward(self)` whenever `_grad_enabled and self.requires_grad`.
