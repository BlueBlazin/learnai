## The idea

`torch.fx.symbolic_trace` turns a Python `nn.Module.forward` method into a flat graph of six node opcodes (`placeholder`, `get_attr`, `call_module`, `call_function`, `call_method`, `output`). Lowering translates that PyTorch-level graph into `forge`'s 25-op core IR while resolving the quirks of Python tracing:

- **Canonicalizing spellings.** `operator.matmul` (`@`), `torch.matmul`, `torch.bmm`, and `torch.mm` all lower to `"matmul"`. Method calls (`x.transpose`, `x.view`, `x.pow`) and function calls (`torch.transpose`, `torch.reshape`, `torch.pow`) lower to the same IR nodes.
- **Decomposing compound ops.** `nn.Linear` lowers to `permute(weight, (1, 0))` + `matmul` (+ optional `add(bias)`). `F.softmax` lowers to stable `amax` -> `sub` -> `exp` -> `sum` -> `div`. `mean` lowers to `sum` divided by a `float32` scalar constant.
- **Separating shape metadata from tensor indexing.** Tracking concrete shapes during lowering lets `getattr(x, "shape")` and `x.size(...)` feed concrete integer dimensions into `view`, `reshape`, `expand`, and `narrow`, while tensor `operator.getitem` lowers slices, integer indices, `None` unsqueezes, and `Ellipsis` into `slice` and `reshape` IR nodes.

## Reference solution (Python)

The reference splits the three structured decompositions into helpers (`_lower_fx_linear`, `_lower_fx_softmax`, `_lower_fx_getitem`) and walks `traced.graph.nodes` in a single forward pass in `from_fx`:

```python
def _lower_fx_softmax(graph, name, x_name, x_shape, dim):
    norm_dim = dim if dim >= 0 else len(x_shape) + dim
    red_shape = tuple(1 if i == norm_dim else d for i, d in enumerate(x_shape))
    graph.add_node(f"{name}_max", "amax", (x_name,), {"dim": norm_dim, "keepdim": True},
                   TensorType.contiguous(red_shape, "float32"))
    graph.add_node(f"{name}_sub", "sub", (x_name, f"{name}_max"), {},
                   TensorType.contiguous(x_shape, "float32"))
    graph.add_node(f"{name}_exp", "exp", (f"{name}_sub",), {},
                   TensorType.contiguous(x_shape, "float32"))
    graph.add_node(f"{name}_sum", "sum", (f"{name}_exp",), {"dim": norm_dim, "keepdim": True},
                   TensorType.contiguous(red_shape, "float32"))
    graph.add_node(name, "div", (f"{name}_exp", f"{name}_sum"), {},
                   TensorType.contiguous(x_shape, "float32"))
    return name, x_shape
```

In `from_fx`, each `placeholder` binds to the corresponding example tensor (`is_weight=False`), while `get_attr` and `nn.Linear` parameters/buffers are extracted as contiguous NumPy arrays into `weights` and registered once with `is_weight=True`. Scalar arguments in arithmetic calls are emitted as `const` nodes via `_as_node`. On `output`, `fx_node.args[0]` is unwrapped whether it is a single node or a tuple/list of nodes. (The reference also attaches optional `sym_shape` and `sym_stops` metadata when view dimensions originate from `x.shape` so later symbolic-shape and dynamic-compile lessons can re-instantiate shapes without re-tracing.)

## Common mistakes

- **Not transposing `nn.Linear.weight`** (`linear_no_transpose`): `nn.Linear` stores weights as `(out_features, in_features)`, so `matmul(x, w)` without `permute((1, 0))` fails whenever `in_features != out_features` and computes the wrong product even when square.
- **Dropping `nn.Linear.bias`** (`linear_drops_bias`): omitting the final `add` when `module.bias is not None` silently shifts outputs.
- **Naive `exp / sum(exp)` softmax** (`softmax_no_max_sub`): omits subtracting `amax(x, dim, keepdim=True)` before `exp`, overflowing to `NaN` on large logits such as `1000.0`.
- **Ignoring `None` in `operator.getitem`** (`getitem_drops_none_axis`): breaks GQA KV broadcasting patterns like `k[:, :, None, :, :].expand(...)`.
- **Not squeezing integer indices in `operator.getitem`** (`getitem_drops_int_squeeze`): leaves a stray size-1 axis on `x[:, 1, :]`.
- **Missing `operator.matmul`** (`missing_operator_matmul`): handling `torch.matmul` while forgetting Python's `@` operator rejects modules using `attn @ v`.

## Complexity

`from_fx` walks each traced FX node once in $O(|V_{\text{FX}}|)$ time, plus $O(\sum |W|)$ to copy model parameters and buffers into contiguous NumPy arrays.

## In the wild

PyTorch 2.15 implements symbolic tracing in `torch/fx/_symbolic_trace.py` (`symbolic_trace`) and reduces over 2,000 ATen operators into a canonical core set via `torch/_decomp/__init__.py` (`core_aten_decompositions()`, 955 decompositions in PyTorch 2.15) and `torch/_prims/__init__.py`.

**The same.** Both `forge.from_fx` and PyTorch's Dynamo/AOTAutograd frontend capture Python tensor programs into an FX graph, decompose high-level operators (`nn.Linear`, `F.softmax`, `mean`) into a compact primitive opset, and separate runtime inputs from immutable parameters/buffers.

**Different.** `torch.fx.symbolic_trace` cannot trace data-dependent control flow or arbitrary Python libraries; PyTorch 2's `TorchDynamo` (`torch/_dynamo`) intercepts CPython frame evaluation at the bytecode level, inserts guards on Python state, and breaks graphs cleanly when it hits untraceable code, whereas `forge.from_fx` assumes a single symbolically traceable `nn.Module`.
