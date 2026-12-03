After this lesson, `forge` lowers a typed SSA graph into a topologically ordered `KernelPlan` of `FusedKernel`s, fusing elementwise producer-consumer chains vertically and shared-input siblings horizontally while keeping views zero-copy and verifying execution with `eval_plan`. This lesson builds the core fusion engine of the `fusion-and-memory` module.

## What is already in your file

Your file includes `Graph`, `Node`, `TensorType`, `ViewDescriptor`, `GraphError`, `ELEMENTWISE_OPS`, `REDUCE_OPS`, `VIEW_OPS`, `DTYPE_TO_NP`, `_eval_single_node_via_graph`, `fold_views`, and `check_partition_acyclic`, plus five given definitions for this lesson:

- `FusedKernel(name, kind, nodes, inputs, outputs, output_shape, node_map, input_views, input_roots, weight_inputs)`: dataclass representing one fused kernel (`kind` is `"elementwise"`, `"reduction"`, `"matmul"`, or `"contiguous"`).
- `KernelPlan(graph, kernels, outputs)`: dataclass holding the view-folded `Graph`, the ordered `list[FusedKernel]`, and `outputs: list[str]`.
- `_resolve_operand_view(graph, name) -> tuple[str, ViewDescriptor]`: traces any node through zero-copy views to `(root_buffer_name, ViewDescriptor)`.
- `_materialize_view_outputs(graph) -> Graph`: clones a view-folded graph and appends a `contiguous` node whenever a graph output is a non-contiguous or non-zero-offset view.
- `_plan_from_clusters(graph, clusters, kinds) -> KernelPlan`: orders `clusters` via `_toposort_clusters` and builds each `FusedKernel` via `_build_kernel_from_cluster`.

Search the file for `# ---- Lesson 100: forge-elementwise-fusion` to find the section banner and your four stubs (`_toposort_clusters`, `_build_kernel_from_cluster`, `eval_plan`, and `fuse_elementwise`).

## Mental model

Elementwise ops (`relu`, `exp`, `tanh`, `add`, `mul`, `where`, and so on) are memory-bandwidth bound: each op reads whole tensors from DRAM and writes whole tensors back for only a few FLOPs per element. Two fusion patterns eliminate those intermediate DRAM round-trips when ops share the same output iteration shape:

- **Vertical (producer-consumer) fusion:** when elementwise cluster $P$ directly feeds elementwise cluster $C$ with the same output shape and merging $P \cup C$ keeps the quotient graph acyclic, $P$ and $C$ merge into one kernel so the intermediate stays in registers. View chains are resolved as zero-copy input and output bindings without merging across an intervening view barrier.
- **Horizontal (sibling multi-output) fusion:** when two elementwise clusters $A$ and $B$ have the same output shape, share at least one non-`const` external input root buffer, and merging $A \cup B$ stays acyclic, they merge into one multi-output kernel that loads the shared input once. Siblings with no shared input do not merge, because fusing unrelated kernels saves zero memory reads while increasing register pressure.

Zero-copy views (`reshape`, `permute`, `slice`, `expand`) never become kernels. Instead, each kernel tracks external operands through `_resolve_operand_view` so later codegen reads strided inputs directly from the root buffer.

> [!CHECK Suppose `a = relu(x)` (shape `(4, 4)`), `b = exp(a)` (shape `(4, 4)`), and `m = matmul(a, w)` (shape `(4, 4)`), with graph outputs `["b", "m"]`. Can `a` and `b` fuse vertically? If they do, what must `outputs` of the `{a, b}` kernel contain?]
> Yes, `a` and `b` fuse legally because `m` does not feed back into `b`. The fused kernel's `outputs` must contain both `"a"` and `"b"`, because `"a"` is consumed outside the cluster by `m` and `"b"` is a graph output.

## Specification

```python
def _toposort_clusters(graph: Graph, clusters: list[set[str]]) -> list[set[str]]: ...

def _build_kernel_from_cluster(
    graph: Graph,
    cluster_nodes: list[str],
    all_clusters: list[set[str]],
    name: str,
    kind: str,
) -> FusedKernel: ...

def eval_plan(plan: KernelPlan, inputs: dict[str, np.ndarray]) -> list[np.ndarray]: ...

def fuse_elementwise(graph: Graph) -> KernelPlan: ...
```

### `_toposort_clusters(graph, clusters)`

- Orders disjoint compute-node `clusters` in a valid topological order respecting every data edge in `graph`, including edges that pass through zero-copy `VIEW_OPS` chains (propagate each compute node's cluster id through `VIEW_OPS` in topological order).
- Deduplicates parallel edges between clusters and ignores intra-cluster edges.
- Raises `GraphError` if the cluster quotient graph contains a cycle.

### `_build_kernel_from_cluster(graph, cluster_nodes, all_clusters, name, kind)`

- `cluster_nodes` is the topologically ordered list of node names in this kernel.
- **`outputs`**: tuple of every node `n` in `cluster_nodes` (preserving `cluster_nodes` order) that is either (1) consumed outside `cluster_nodes` by any non-view node (directly or via a view whose `_resolve_operand_view` root is `n`), (2) the resolved root of any node in `graph.outputs`, or (3) directly in `graph.outputs`. If none match, falls back to `(cluster_nodes[-1],)`.
- **`inputs`, `input_roots`, `input_views`, `weight_inputs`, `node_map`**:
  - `node_map` maps every node in `cluster_nodes` to its `Node`.
  - For each operand `inp` of each node in `cluster_nodes` where `inp` is outside `cluster_nodes`:
    - If `graph.nodes[inp].op == "const"`, record `node_map[inp] = graph.nodes[inp]` and do not add `inp` to `inputs`.
    - Otherwise resolve `root, vd = _resolve_operand_view(graph, inp)`, set `input_roots[inp] = root`, `input_views[inp] = vd`, record both `inp` and `root` in `node_map`, append `root` to `inputs` (deduplicated in first-seen order), and add `root` to `weight_inputs` if `graph.nodes[root].attrs.get("is_weight", False)` is truthy.
- **`output_shape`**: `graph.nodes[outputs[-1]].type.shape`, except when `kind == "reduction"`, where it is the shape among `outputs` with the largest element count (`math.prod(shape)`).

### `eval_plan(plan, inputs)`

- Evaluates `plan.graph` kernel by kernel in `plan.kernels` order using NumPy arrays and `_eval_single_node_via_graph`.
- Loads every node in `plan.graph.inputs` from `inputs` (casting to `DTYPE_TO_NP[node.type.dtype]` if typed); raises `GraphError` if any graph input is missing. Loads every `"const"` node from `node.attrs["value"]`.
- Before executing each node inside a kernel (and before returning `plan.outputs`), lazily evaluates any uncomputed `VIEW_OPS` chain needed for its operands; raises `GraphError` if a required non-view operand has not yet been computed.
- Returns `[np.asarray(env[out]) for out in plan.outputs]`.

### `fuse_elementwise(graph)`

- Does not mutate `graph`. First prepares `g = _materialize_view_outputs(fold_views(graph))`.
- Creates one initial singleton cluster per compute node in `g.topo_sort()`, skipping `"input"`, `"const"`, and `VIEW_OPS`. Assigns kind `"elementwise"` for `ELEMENTWISE_OPS`, `"reduction"` for `REDUCE_OPS`, `"matmul"` for `"matmul"`, and `"contiguous"` otherwise.
- **Vertical pass (fixed point):** merges an `"elementwise"` producer cluster `pi` and an `"elementwise"` consumer cluster `ci` (where `pi` directly feeds `ci`) when they share identical output shape and `check_partition_acyclic(g, trial)` is `True`. View chains are resolved as zero-copy input and output bindings without merging across an intervening view barrier (because `check_partition_acyclic` treats unlisted view nodes as singletons).
- **Horizontal pass (fixed point):** merges two `"elementwise"` clusters `i` and `j` when they share identical output shape, share at least one non-`const` external input root buffer, and `check_partition_acyclic(g, trial)` is `True`.
- Non-elementwise ops (`matmul`, reductions, `contiguous`) remain in singleton kernels.
- Packages the result with `_plan_from_clusters(g, clusters, kinds)`.

## Example

Consider the graph with input `x` of shape `(2, 3)`, vertical chain `a = relu(x) -> b = exp(a) -> c = tanh(b)`, and sibling `d = neg(x)` with outputs `["c", "d"]`:

- `fuse_elementwise(g)` fuses `a -> b -> c` vertically and then merges sibling `d` horizontally (both read `x` and have shape `(2, 3)`), yielding **1** `FusedKernel` (`kind == "elementwise"`, `inputs == ("x",)`, `set(outputs) == {"c", "d"}`, `output_shape == (2, 3)`).
- On `x = [[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]]` (float32), `eval_plan(plan, {"x": x})` returns:
  - `c[0] = [0.761594, 0.761594, 0.991329]`
  - `d[0] = [1.0, 0.0, -1.0]`

## Constraints

- `fuse_elementwise` must not mutate the input `graph`.
- Float32 outputs from `eval_plan` must match `eval_graph` within `rtol=1e-4, atol=1e-5`.
- Cost checks assert minimal kernel counts for vertical chains, shared-input horizontal siblings, and barrier-separated graphs, while asserting that mismatched broadcast shapes, unrelated siblings, and cyclic diamonds stay separate.

## Why this matters

Unfused eager execution launches a separate GPU kernel for every activation, bias add, and scaling op, spending almost all execution time waiting on HBM reads and writes. OpenXLA's `InstructionFusion` and `MultiOutputFusion` (`xla/service/instruction_fusion.cc`) and TorchInductor's `Scheduler` (`torch/_inductor/scheduler.py`) apply these exact vertical and shared-input horizontal fusion rules, checking cycle legality and shape equality so multi-op pointwise chains collapse into a single memory pass.
