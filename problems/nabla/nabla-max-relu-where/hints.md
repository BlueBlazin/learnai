Start with `ReluBackward` and `WhereBackward`. For `relu`, remember that PyTorch defines the subgradient at `0` as `0`, so the mask uses strict inequality `>` rather than `>=`. For `where`, `condition` carries no gradient edge; each of `a` and `b` gets `where(cond, grad, 0.0)` or `where(cond, 0.0, grad)` only when its `next_edges` entry has `function is not None`, and the engine un-broadcasts automatically.

---

For `AmaxBackward`, reuse `_expand_reduced_grad` from the previous lesson on both `out` and `grad` so `keepdim=False` axes are re-inserted before comparing `x.data == out_exp.data`. Convert the boolean mask to `grad.dtype`, sum it over `self.dims` with `keepdim=True` to count tied maxima per slice, and divide `mask / counts` before multiplying by `g_exp` in `nabla`.

---

For `MaxDimBackward`, only the single `indices_data` position per reduced slice receives `grad`. When `not self.keepdim` and the input has rank `>= 1`, unsqueeze both `grad` and `indices_data` along `self.dim` so their shapes match `scatter_add_` into a zeros buffer of `self.input_shape`. When `_grad_enabled and g.requires_grad`, wrap the scattered result with the given `_ScatterAddBackward(g, self.dim, idx)` so higher-order differentiation works later.

---

For `MaximumBackward`, handle all three cases per element (`a > b`, `a == b`, `a < b`): weight `a` by `1` where strictly greater and `0.5` where equal, and weight `b` by `1` where strictly less and `0.5` where equal. Check `self.next_edges[i].function is not None` before multiplying by `grad`, and remember that `maximum(a, b)` raises `TypeError` when `b` is not a `Tensor`.
