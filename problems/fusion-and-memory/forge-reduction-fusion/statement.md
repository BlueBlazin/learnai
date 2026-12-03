After this lesson, `forge` fuses elementwise prologues, scalar epilogues, and last-axis broadcast row epilogues into reduction kernels (`sum`, `amax`) so RMSNorm compiles to a single kernel and Softmax compiles to two kernels without illegally merging dependent reductions. This lesson builds the reduction fusion pass of the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `FusedKernel`, `KernelPlan`, `REDUCE_OPS`, `ELEMENTWISE_OPS`, `VIEW_OPS`, `check_partition_acyclic`, `_resolve_operand_view`, `_plan_from_clusters`, `fuse_elementwise`, `eval_plan`, and `from_fx`, plus one given helper for this lesson:

- `_reduction_axis_info(in_shape, dim) -> tuple[int, int, int] | None`: for a full reduction (`dim=None`) or single-axis reduction (`dim=int` or 1-element `tuple`), returns `(outer_size, reduce_size, inner_size)`. Returns `None` for multi-axis reductions (`len(dim) != 1`). A reduction along the last axis (or a full reduction) has `inner_size == 1`.

Search the file for `# ---- Lesson 110: forge-reduction-fusion` to find the section banner and your three stubs (`_reduction_outer_shape`, `_can_fuse_into_reduction`, and `fuse_reductions`).

## Mental model

A single-axis reduction over input shape `red_in_shape` collapses one axis to produce `red_out_shape`. Three elementwise regions around a reduction can execute inside the same workgroup pass without writing intermediates to DRAM:

| role | position relative to reduction | required candidate shape | extra constraint |
|---|---|---|---|
| `"prologue"` | feeds the reduction cluster | `cand_shape == red_in_shape` | elementwise ops only |
| `"scalar_epilogue"` | consumes the reduction cluster | `cand_shape == red_out_shape` | elementwise ops only |
| `"row_epilogue"` | consumes the reduction cluster | `cand_shape == red_in_shape` | last-axis or full reduction (`inner_size == 1`) |

Two rules keep reduction fusion sound for GPU lowering:

1. **At most one reduction per kernel.** Two reductions (such as `amax` followed by `sum` in Softmax, or reductions along two different axes) never merge into one kernel in this pass.
2. **Last-axis guard for `"row_epilogue"`.** A broadcast row epilogue (like `x * inv_rms * weight` in RMSNorm or `exp_x / row_sum` in Softmax) reuses the reduced scalar while iterating across the reduced row inside the same workgroup. When `inner_size != 1` (reducing an outer axis such as `dim=0` of a 2-D matrix), elements of a reduction slice are strided across columns, so `"row_epilogue"` stays unfused.

> [!CHECK Softmax on shape `(2, 4)` along `dim=-1` lowers to `m = amax(x)`, `shifted = sub(x, m)`, `ex = exp(shifted)`, `s = sum(ex)`, `y = div(ex, s)`. Why does `fuse_reductions` produce 2 kernels instead of 1?]
> Every reduction kernel may hold at most one reduction op (`amax` and `sum` cannot merge into one pass). `amax` runs in one reduction kernel; `sub -> exp` fuses into `sum` as its prologue and `div` fuses into `sum` as its row epilogue, giving 2 kernels total.

## Specification

```python
def _reduction_outer_shape(graph: Graph, reduce_name: str) -> tuple[int, ...]: ...

def _can_fuse_into_reduction(
    graph: Graph,
    red_cluster: set[str],
    cand_cluster: set[str],
    role: str,
) -> bool: ...

def fuse_reductions(graph: Graph) -> KernelPlan: ...
```

### `_reduction_outer_shape(graph, reduce_name)`

- Returns the concrete output shape tuple `graph.nodes[reduce_name].type.shape` of reduction node `reduce_name`.

### `_can_fuse_into_reduction(graph, red_cluster, cand_cluster, role)`

- Checks whether `cand_cluster` can legally merge into `red_cluster` under `role`:
  - `red_cluster` must contain exactly one node whose `op` is in `REDUCE_OPS`; otherwise return `False`.
  - Every node in `cand_cluster` must have `op in ELEMENTWISE_OPS`; otherwise return `False`.
  - Every typed node in `cand_cluster` must share one uniform shape `cand_shape` (if `len(cand_shapes) != 1`, return `False`).
  - Let `red_node` be the sole reduction node, `red_in_shape = graph.nodes[red_node.inputs[0]].type.shape`, and `red_out_shape = red_node.type.shape`.
  - If `role == "prologue"`: return `cand_shape == red_in_shape`.
  - If `role == "scalar_epilogue"`: return `cand_shape == red_out_shape`.
  - If `role == "row_epilogue"`: compute `axis_info = _reduction_axis_info(red_in_shape, red_node.attrs.get("dim", None))`. Return `False` if `axis_info is None or axis_info[2] != 1`; otherwise return `cand_shape == red_in_shape`.
  - For any other `role`: return `False`.

### `fuse_reductions(graph)`

- Does not mutate `graph`. Starts from `base = fuse_elementwise(graph)`, extracting `g = base.graph`, `clusters = [set(k.nodes) for k in base.kernels]`, and `kinds = [k.kind for k in base.kernels]`.
- Repeats to fixed point, checking `_can_fuse_into_reduction` and `check_partition_acyclic(g, trial)` before every merge (merged cluster keeps `kind = "reduction"`):
  1. **Prologue pass:** merges an `"elementwise"` cluster `pi` feeding any `REDUCE_OPS` or `ELEMENTWISE_OPS` node in a `"reduction"` cluster `ri` (resolving operands via `_resolve_operand_view`) under `role="prologue"`.
  2. **Scalar epilogue pass:** merges an `"elementwise"` cluster `ci` consuming any node in a `"reduction"` cluster `ri` (through non-`const` operands resolved via `_resolve_operand_view`) under `role="scalar_epilogue"`.
  3. **Row epilogue pass:** merges an `"elementwise"` cluster `ci` consuming any node in a `"reduction"` cluster `ri` (through non-`const` operands resolved via `_resolve_operand_view`) under `role="row_epilogue"`.
- Never merges two reduction clusters or non-elementwise clusters (`matmul`, `contiguous`) into a reduction cluster.
- Packages the resulting clusters with `_plan_from_clusters(g, clusters, kinds)`.

## Example

Let `x = [[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 1.0, 2.0]]` (shape `(2, 4)`, float32):

1. **RMSNorm** (`x * rsqrt(mean(x^2, dim=-1, keepdim=True) + 1e-5) * w`, with `w = [1, 1, 1, 1]`):
   - `x.pow(2)` fuses as `"prologue"`, `mean` + `add` + `rsqrt` fuse as `"scalar_epilogue"`, and `x * inv * w` fuses as `"row_epilogue"`.
   - `fuse_reductions` produces **1** fused `"reduction"` kernel with `output_shape == (2, 4)`.
   - `eval_plan` row 0 is `[0.365148, 0.730296, 1.095444, 1.460592]`.
2. **Softmax** (`F.softmax(x, dim=-1)`):
   - `amax` and `sum` remain in separate reduction kernels, while `sub`, `exp`, and `div` fuse into reduction kernels.
   - `fuse_reductions` produces **2** `"reduction"` kernels (1 reduction op each).
   - `eval_plan` row 0 is `[0.032059, 0.087144, 0.236883, 0.643914]`.

## Constraints

- `fuse_reductions` must not mutate the input `graph`.
- Every kernel in the returned `KernelPlan` may contain at most 1 op from `REDUCE_OPS`, and the cluster partition must be acyclic.
- Float32 outputs from `eval_plan` must match `eval_graph` (and PyTorch where lowered via `from_fx`) within `rtol=1e-4, atol=1e-5`.
- Cost checks assert minimal kernel counts: 1 kernel for RMSNorm, 2 kernels for Softmax and LayerNorm, and unfused row epilogues when `inner_size != 1` or when a barrier creates a cycle.

## Why this matters

Normalization layers (`RMSNorm`, `LayerNorm`) and `Softmax` dominate memory traffic in Transformer blocks if their squaring, shifting, exponentiating, and scaling run as separate elementwise kernels. TorchInductor (`torch/_inductor/scheduler.py`, `can_fuse_reduction_pair` and `Scheduler.can_fuse`) and OpenXLA (`InstructionFusion` input/output reduction fusion) fold elementwise prologues and epilogues around each reduction pass while refusing to merge incompatible reduction axes or cyclic barriers.
