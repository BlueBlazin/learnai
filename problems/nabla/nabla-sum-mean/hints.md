Start with `_expand_reduced_grad(grad, input_shape, dims, keepdim)`. Notice why the sorted order of `dims` matters when calling `out = out.unsqueeze(d)` in a loop: inserting a size-1 axis at `d = 0` shifts later axis indices right by one, which lands each subsequent axis `d` in `dims` at its exact original position in `input_shape`.

---

Check the `keepdim=True` branch of `_expand_reduced_grad`: when `keepdim` is `True`, the reduced axes are already present with size `1` in `grad`, so you must skip all `unsqueeze` calls and go straight to `out.expand(input_shape)`.

---

In `Tensor.mean`, use `_normalize_reduce_dims(dim, self.ndim)` for both `SumBackward` and `MeanBackward` so negative axes, tuples of axes, `dim=None`, and `dim=()` all normalize consistently. Compute `count` as the product of `self.shape[d]` for `d in dims` only (not `self.numel()`).

---

Write both `SumBackward.apply` and `MeanBackward.apply` solely in terms of `_expand_reduced_grad` and `nabla` division (`/ self.count`), never `.data` arithmetic. Because `unsqueeze`, `expand`, and `/` are all differentiable `nabla` operations, calling `apply` with `_grad_enabled = True` automatically builds the second-order graph.
