Inspect what `torch.fx.symbolic_trace(module).graph.nodes` contains for a small model before writing the main loop. Keep four dictionaries as you walk the FX nodes in order: `node_map` (FX node name -> forge node name), `shapes` (node name -> concrete shape tuple), `dtypes` (node name -> IR dtype string), and `shape_tuples` / `dim_values` for unpacked `x.shape` and `x.size(...)` results.

---

For `nn.Linear` (`_lower_fx_linear`), PyTorch stores `weight` with shape `(out_features, in_features)`, so emit a `permute` with `dims=(1, 0)` before `matmul(x, wt)`. Only add the weight or bias input to `graph` and `weights` if that name is not already in `graph` (a module can call the same `nn.Linear` twice). For `F.softmax` (`_lower_fx_softmax`), normalize negative `dim` using `len(x_shape)` and emit `amax(keepdim=True)`, `sub`, `exp`, `sum(keepdim=True)`, and `div` so large logits never overflow.

---

For `operator.getitem`, check first whether `src_fx.name` is in `shape_tuples`: if so, store `shape_tuples[src_fx.name][idx]` in `dim_values[name]` without emitting any IR node. Otherwise call `_lower_fx_getitem`: normalize `index` into a tuple, expand `Ellipsis` and pad trailing `slice(None)`, then walk each item: `None` appends `1` to `final_shape` (triggering a `reshape`), an `int` slices `[pos : pos+1 : 1]` and omits that axis from `final_shape` (triggering both `slice` and `reshape`), and a `slice` uses `item.indices(dim_size)`.

---

Handle both `call_function` and `call_method` variants for `transpose`, `permute`, `reshape`/`view`, `expand`, `narrow`, `sum`, `amax`, `mean`, and arithmetic ops. Remember that `mean` decomposes into `sum` divided by a float32 constant `prod(in_shape) // max(1, prod(out_shape))`, and on the `output` FX node, `fx_node.args[0]` is either a single `torch.fx.Node` or a tuple/list of nodes.
