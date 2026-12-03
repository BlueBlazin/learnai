In this module you build the frontend and optimization pipeline of `forge`, a standalone ML compiler written in one growing Python file (`forge.py`) across eight lessons. Every lesson runs on CPU using standard Python, NumPy, and PyTorch 2.15 (`torch.fx`). When the module is complete, `forge` captures real PyTorch `nn.Module`s into a typed Static Single Assignment (SSA) graph IR, infers shapes and strides, optimizes the graph, tracks symbolic dimensions with specialization guards, and partitions joint forward-backward graphs by minimum cut:

```python
import torch
import forge

# 1. Capture a PyTorch module with torch.fx and run the reference interpreter
graph, weights = forge.from_fx(module, example_x)
forge.infer_types(graph)
out = forge.eval_graph(graph, {"x": example_x.numpy(), **weights})[0]

# 2. Simplify the SSA graph (DCE, CSE, constant folding, algebraic rewrites, view folding)
opt = forge.fold_views(forge.simplify_algebra(forge.eliminate_common_subexpressions(
    forge.eliminate_dead_code(graph)
)))

# 3. Record symbolic shape guards and partition joint forward-backward graphs
env = forge.ShapeEnv()
sym_shapes = forge.infer_symbolic_shapes(opt, env)
fwd, bwd, saved = forge.mincut_partition(joint_graph, ["x"], ["dy"])
```

Later modules (`fusion-and-memory` and `compiler-codegen`) continue the same `forge.py` file to fuse operators, plan a static GPU memory arena, and emit live WebGPU (WGSL) shaders.

## 1. The SSA graph IR and core opset

A `forge.Graph` is a directed acyclic graph in Static Single Assignment form. Every `Node` defines one immutable named value (`name`) produced by an operation (`op`) from ordered producer names (`inputs`), static attributes (`attrs`), and an optional `TensorType(shape, strides, dtype)`.

| op group | operations | role in the compiler |
|---|---|---|
| sources | `input`, `const` | runtime activations (`is_weight=False`), immutable parameters/buffers (`is_weight=True`), and inline constants |
| elementwise | `neg`, `exp`, `log`, `sqrt`, `rsqrt`, `silu`, `relu`, `tanh`, `add`, `sub`, `mul`, `div`, `pow`, `gt`, `lt`, `eq`, `where` | point-by-point math with NumPy/PyTorch broadcasting and `bool < int64 < float32` promotion |
| reductions and contraction | `sum`, `amax`, `matmul` | axis reductions (`dim`, `keepdim`) and 2-D or batched matrix multiplication |
| views and layout | `reshape`, `permute`, `slice`, `expand`, `contiguous` | zero-copy metadata transforms plus explicit contiguous materialization |

Keeping the opset to 25 canonical operations mirrors PyTorch's Core ATen and PrimTorch decomposition strategy. High-level calls such as `nn.Linear`, `F.softmax`, and `torch.mean` decompose during lowering so every downstream pass handles one small, uniform vocabulary.

## 2. Lowering `torch.fx` and inferring types

`torch.fx.symbolic_trace` records a PyTorch module as a flat graph of six opcodes: `placeholder`, `get_attr`, `call_module`, `call_function`, `call_method`, and `output`. Lowering resolves the real quirks of FX tracing:

- Python operators and `torch.*` functions map to different targets (`operator.matmul` for `@` vs `torch.matmul`).
- Methods and functions split across opcodes (`x.transpose(1, 2)` is `call_method`, while `torch.transpose(x, 1, 2)` is `call_function`).
- `operator.getitem` handles both shape unpacking (`B, T, C = x.shape` after `getattr(x, "shape")`) and tensor slicing or `None` unsqueezing.
- `torch.nn.functional` wrappers carry default and private keyword arguments (`inplace=False`, `_stacklevel=3`, `dtype=None`).

Once lowered, shape and stride inference propagates `TensorType` in topological order. Elementwise and reduction outputs are contiguous; views (`permute`, `slice`, `expand`) transform strides directly so non-contiguous layouts stay explicit for view folding and index lowering.

## 3. Graph rewrites, views, guards, and partitioning

- **DCE, CSE, and algebraic passes.** Dead-code elimination walks backward from `graph.outputs` while keeping non-weight runtime inputs intact. Common subexpression elimination hashes nodes in topological order with canonical operand sorting for commutative ops (`add`, `mul`, `eq`). Algebraic passes fold constant subgraphs and apply identity rewrites while guarding IEEE `NaN`/`Inf` hazards (`x * 0`, `x - x`).
- **View folding.** Consecutive `permute`, `slice`, `expand`, and compatible `reshape` nodes compose into one `(offset, shape, strides)` descriptor. A `contiguous` copy is inserted only when a `reshape` crosses a non-contiguous stride boundary.
- **Symbolic shapes and guards.** Following PyTorch's `ShapeEnv`, dimensions of size `0` or `1` specialize as concrete constants (to capture empty tensors and broadcast axes), while sizes `>= 2` become symbolic dimensions guarded by `s >= 2`.
- **Min-cut partitioning.** Following AOTAutograd, splitting a joint forward-backward graph casts activation saving versus recomputation as an s-t min-cut problem where expensive ops (`matmul`) are pinned to forward and cheap fusible intermediates can be recomputed in backward.

## 4. The lessons

| order | lesson | what you build |
|---|---|---|
| 1 | `forge-ssa-ir` | `Graph` builders, `users`, `topo_sort`, `validate`, and the NumPy interpreter `eval_graph` |
| 2 | `forge-fx-lower` | `from_fx` lowering PyTorch `nn.Module`s (RMSNorm, SwiGLU, attention, `nn.Linear`, `F.softmax`) |
| 3 | `forge-shape-inference` | `promote_dtype`, `broadcast_shapes`, matmul/reduce/view type rules, and `infer_types` |
| 4 | `forge-dce-cse` | `replace_all_uses`, backward-reachability DCE, and value-numbering CSE |
| 5 | `forge-algebraic-simplify` | constant folding and fixed-point algebraic rewrites with IEEE finite guards |
| 6 | `forge-view-folding` | `ViewDescriptor` stride composition, axis coalescing, and minimal `contiguous` insertion |
| 7 | `forge-symbolic-shapes` | `SymDim`, `ShapeEnv` `0`/`1` specialization, symbolic inference, and `check_guards` |
| 8 | `forge-mincut-partition` | Edmonds-Karp max-flow and AOTAutograd split-node forward-backward partitioning |

## 5. How the lessons work

- **One growing file.** Your solution is the single `forge.py` file. Each lesson seeds from your accepted file of the previous lesson, and every submit reruns all earlier lessons in the chain as regression checks.
- **No `dyad` or `nabla` dependency.** `forge` is standalone and uses standard Python, NumPy, and PyTorch 2.15 directly.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference implementation of that lesson's pieces and continue. The lesson then shows as adopted, not solved.
