After this lesson, `forge` can trace real PyTorch `nn.Module`s with `torch.fx.symbolic_trace` and lower them into `forge.Graph` SSA IR whose `eval_graph` outputs match PyTorch 2.15. This lesson builds the frontend importer of the `compiler-ir` module.

## What is already in your file

Your file includes your completed SSA IR from `forge-ssa-ir` (`Graph`, `Node`, `TensorType`, `GraphError`, `ALL_OPS`, `UNARY_OPS`, `eval_graph`) plus three given helpers for this lesson:

- `_FX_UNARY_FUNCS`: maps unary `operator.*`, `torch.*`, and `torch.nn.functional.*` callables (`operator.neg`, `torch.neg`, `torch.exp`, `torch.log`, `torch.sqrt`, `torch.rsqrt`, `torch.relu`, `F.relu`, `torch.tanh`, `F.tanh`, `F.silu`) to their forge IR op names.
- `_FX_BINARY_FUNCS`: maps binary callables (including both `operator.matmul` and `torch.matmul`, `torch.bmm`, `torch.mm`) to their forge IR op names.
- `_torch_dtype_to_str(dtype)`: converts a `torch.dtype` to `"bool"`, `"int64"`, or `"float32"`.

Search the file for `forge-fx-lower` to find the section banner and your four stubs (`_lower_fx_linear`, `_lower_fx_softmax`, `_lower_fx_getitem`, and `from_fx`). The tests judge `from_fx` directly; the three `_lower_fx_*` stubs are suggested helpers you may use or structure as you prefer.

## Mental model

When `torch.fx.symbolic_trace(module)` traces a PyTorch model, it walks Python bytecode with proxy tensors and records a linear graph of six node opcodes (`node.op`):

| `node.op` | what PyTorch emits | how `forge` lowers it |
|---|---|---|
| `placeholder` | a `forward` argument | `add_input(..., is_weight=False)` using shape and dtype from `example_inputs` |
| `get_attr` | parameter or buffer path (e.g. `"norm.weight"`) | resolve dotted attribute on `traced`, `add_input(..., is_weight=True)` once, store NumPy array in `weights` |
| `call_module` | leaf `nn.Module` (`nn.Linear`, `nn.SiLU`, `nn.ReLU`, `nn.Tanh`, `nn.Identity`) | look up `traced.get_submodule(target)` and decompose into core IR ops |
| `call_function` | `operator.*`, `torch.*`, `F.*`, `getattr` | map operators/functions, unpack shapes, decompose `F.softmax` and `torch.mean` |
| `call_method` | method on a tensor (`x.transpose`, `x.view`, `x.pow`, `x.size`) | `args[0]` is receiver `self`; map to core IR ops or shape queries |
| `output` | `args=(val,)` or `args=((v1, v2),)` | unwrap single node or tuple/list into `graph.set_outputs(...)` |

Four real PyTorch 2.15 tracing behaviors require explicit handling:

1. **Duplicate spellings for the same op.** `torch.matmul(a, b)` and `a @ b` (`operator.matmul`) emit different targets. Similarly, `x.transpose(1, 2)` is a `call_method` while `torch.transpose(x, 1, 2)` is a `call_function`.
2. **Overloaded `operator.getitem`.** Both `B, T, C = x.shape` (after `getattr(x, "shape")`) and tensor slicing or unsqueezing (`k[:, :, None, :, :]`, `x[:, :-1, :]`) trace to `operator.getitem`. Your lowerer must track concrete shapes so shape-tuple indexing produces integers for downstream `view`, `reshape`, `expand`, and `narrow` calls, while tensor indexing emits `slice` and `reshape` IR nodes.
3. **Private and default kwargs.** `F.silu(x)` records `kwargs={"inplace": False}` and `F.softmax(x, dim=-1)` records `kwargs={"dim": -1, "_stacklevel": 3, "dtype": None}`. Ignore private kwargs and read `dim` from `kwargs` or positional `args`.
4. **Shared weights.** A parameter or buffer used twice emits multiple `get_attr` nodes (or shared modules). Add each weight input name to `graph` and `weights` only once and reuse that IR node name.

> [!CHECK When a PyTorch module returns two tensors (`return y1, y2`), what is `fx_node.args` on the `output` FX node?]
> `fx_node.args` is always a 1-element tuple wrapping the return value, so for `return y1, y2` it is `((y1_node, y2_node),)`. Taking `fx_node.args[0]` yields the inner tuple `(y1_node, y2_node)`, whereas for a single return `return y1`, `fx_node.args[0]` is `y1_node` directly.

## Specification

```python
def from_fx(
    module: nn.Module,
    example_inputs: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
) -> tuple[Graph, dict[str, np.ndarray]]: ...
```

### Inputs and return value

- `module`: a `torch.fx`-traceable PyTorch `nn.Module`.
- `example_inputs`: a single `torch.Tensor` or a tuple/list of `torch.Tensor`s matching `module.forward`'s positional arguments.
- Returns `(graph, weights)`:
  - `graph`: a valid `forge.Graph` whose runtime inputs (`placeholder`s) have `is_weight=False` and whose parameters/buffers have `is_weight=True`. Every node carries a concrete `TensorType` (or has shapes consistent with `example_inputs`).
  - `weights`: a `dict[str, np.ndarray]` mapping each weight input node name to a C-contiguous NumPy array matching the node's IR dtype.

### Required FX lowering coverage

- **`placeholder`:** bind each placeholder in order to the matching example tensor's shape and dtype (`_torch_dtype_to_str(ex.dtype)`).
- **`get_attr`:** resolve dotted attribute paths (such as `"norm1.weight"`) on `traced`, detach to contiguous NumPy in its IR dtype, and add as a weight input (`is_weight=True`) once per unique path.
- **`call_module`:**
  - `nn.Linear`: add weight input (`f"{target}.weight"`), transpose with `permute` (`dims=(1, 0)`), emit `matmul(x, wt)`, and if `module.bias is not None`, add bias input (`f"{target}.bias"`) and emit `add`.
  - `nn.SiLU`, `nn.ReLU`, `nn.Tanh`: emit `"silu"`, `"relu"`, `"tanh"`.
  - `nn.Identity`: forward the input node unchanged.
  - Any other leaf module raises `GraphError`.
- **`call_function`:**
  - `getattr(x, "shape")` records the concrete shape tuple of `x`; `getattr(x, "T")` emits `permute` reversing all axes; any other attribute raises `GraphError`.
  - `operator.getitem`: on a tracked shape tuple, records the concrete integer dimension; on a tensor, lowers slices (with start, stop, step, including negative bounds), integer indices (selecting a slice of width 1 and squeezing that axis via `reshape`), `None` entries (inserting a size-1 axis via `reshape`), and `Ellipsis` (`...`) to `slice` and/or `reshape` IR nodes.
  - `F.softmax` and `torch.softmax`: decompose along `dim` (default `-1`, supporting negative axes) into numerically stable `amax(keepdim=True)` -> `sub` -> `exp` -> `sum(keepdim=True)` -> `div`.
  - `_FX_UNARY_FUNCS` and `_FX_BINARY_FUNCS`: lower to the mapped IR op. Python scalars passed as operands (such as `scores * 0.5` or `var + 1e-5`) lower to `const` nodes.
  - `torch.where`, `torch.sum`, `torch.amax`, `torch.mean` (decomposed into `sum` divided by a `float32` constant equal to the number of reduced elements), `torch.transpose`, `torch.permute`, `torch.reshape`, `torch.narrow` (lowered to `slice`), and `F.linear`.
  - Any unsupported function raises `GraphError`.
- **`call_method`:**
  - Binary (`add`, `sub`, `mul`, `div`, `pow`), unary (`UNARY_OPS`), reductions (`sum`, `amax`, `mean`), `view` and `reshape` (variadic or tuple shape, supporting `-1` and unpacked dim nodes), `transpose`, `permute`, `expand` (variadic or tuple shape, supporting `-1` and unpacked dim nodes), `contiguous`, `narrow`, `unsqueeze` (supporting negative dims), and `size()` / `size(dim)`.
  - Any unsupported method raises `GraphError`.
- **`output`:** supports both single-tensor and tuple/list returns.

## Example

Trace a two-line module `TinyGate` with `self.proj = nn.Linear(3, 2, bias=True)` where `weight = [[1.0, 0.0, -1.0], [0.5, 1.0, 0.0]]`, `bias = [0.25, -0.5]`, and `forward(x)` returns `F.softmax(self.proj(x), dim=-1)` on `x = [[1.0, 2.0, 0.0], [-1.0, 0.5, 1.0]]`:

1. `from_fx(mod, x)` adds `"x"` (`is_weight=False`), `"proj.weight"` and `"proj.bias"` (`is_weight=True`, both in `weights`).
2. `self.proj(x)` lowers to `permute(proj.weight, (1, 0))` -> `matmul(x, proj_wt)` -> `add(proj_mm, proj.bias)`, producing logits `[[1.25, 2.0], [-1.75, -0.5]]`.
3. `F.softmax(..., dim=-1)` decomposes into five IR nodes (`amax`, `sub`, `exp`, `sum`, `div`).
4. `eval_graph(graph, {"x": x.numpy(), **weights})[0]` returns `[[0.320821, 0.679179], [0.222700, 0.777300]]`, matching `mod(x)` within `3e-8`.

## Constraints

- Lowered graphs must pass `graph.validate()` and produce `eval_graph` outputs matching PyTorch 2.15 within `rtol=1e-4`, `atol=1e-5` on `float32` (and exact equality on `int64` and `bool`).
- Unsupported FX modules, functions, methods, or attributes must raise `GraphError`.

## Why this matters

Every PyTorch compiler backend, including TorchInductor (`torch._inductor`) and ExecuTorch, begins by walking a `torch.fx.GraphModule` and lowering Python-level operators, methods, and leaf modules into a small canonical IR (`torch._decomp.core_aten_decompositions()` decomposes 943 high-level ATen ops in PyTorch 2.15). Catching the real FX quirks here (such as `operator.matmul` vs `torch.matmul` and `operator.getitem` overloading) makes every downstream optimization pass independent of how the PyTorch model was written.
