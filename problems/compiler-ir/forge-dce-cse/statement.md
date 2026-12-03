After this lesson, `forge` can clean up SSA graphs by rewriting uses (`replace_all_uses`), removing unreachable nodes (`eliminate_dead_code`), and deduplicating redundant expressions (`eliminate_common_subexpressions`), including commutative operand pairs. This lesson introduces the first graph optimization passes of the `compiler-ir` module.

## What is already in your file

Your file includes `Graph`, `Node`, `GraphError`, `Graph.clone()`, `Graph.topo_sort()`, `Graph.validate()`, and `eval_graph`, plus two given definitions for this lesson:

- `COMMUTATIVE_OPS = frozenset({"add", "mul", "eq"})`: the binary ops whose result does not change when their two operands are swapped.
- `_const_key(node) -> tuple[str, tuple[int, ...], bytes]`: returns a hashable key `(dtype_str, shape, raw_bytes)` uniquely identifying a `const` node's value, dtype, and shape.

Search the file for `forge-dce-cse` to find the section banner and your four stubs (`replace_all_uses`, `eliminate_dead_code`, `_cse_key`, and `eliminate_common_subexpressions`). The tests judge `replace_all_uses`, `eliminate_dead_code`, and `eliminate_common_subexpressions`; `_cse_key` is a suggested helper stub.

## Mental model

Lowering high-level models and running rewrite passes both leave behind dead intermediate nodes and duplicated subexpressions (for example, recomputing `x + y` and `y + x`, or emitting two identical scalar constants `1e-5`). Two classic SSA passes eliminate this waste:

1. **Dead-Code Elimination (DCE) by backward reachability.** A single pass that deletes nodes with zero users fails on dead chains such as `d1 = exp(a)` -> `d2 = relu(d1)`: `d1` still has a user (`d2`) until `d2` is removed. Instead, walk backward from `graph.outputs` to mark every reachable node as live, then keep only live nodes plus all non-weight runtime inputs (`op == "input"` with `is_weight=False`) so the graph's external input signature stays unchanged. Unreachable compute nodes, constants, and unused weight inputs (`is_weight=True`) are dropped.
2. **Common Subexpression Elimination (CSE) by hash-consing value numbering.** Walk nodes in topological order, maintaining a map `remap` of replaced node names and a table `seen` mapping each structural key to the first node that computed it. For each node:
   - Rewrite its `inputs` through `remap` first. Remapping before hashing enables cascading CSE in a single pass: if `s2 = add(b, a)` merges into `s1 = add(a, b)`, then downstream `e2 = exp(s2)` becomes `exp(s1)` and merges into `e1 = exp(s1)`.
   - Compute a key from `(op, canonical_inputs, semantic_attrs)`. Sort `inputs` only when `op in COMMUTATIVE_OPS`. Never merge `input` nodes, and key `const` nodes with `_const_key`.
   - If the key is already in `seen`, record `remap[name] = seen[key]`. Otherwise record `seen[key] = name`.
   - Finally remap `graph.outputs` and run `eliminate_dead_code` to remove the replaced duplicates.

> [!CHECK Why must CSE include attributes such as `dim`, `keepdim`, `shape`, and `dims` in its key, and why must it NOT sort operands for `sub` or `matmul`?]
> `sum(x, dim=0, keepdim=True)` and `sum(x, dim=1, keepdim=False)` share the same op and input `x` but compute completely different tensors. Likewise, `sub(a, b)` and `sub(b, a)` differ in sign, and `matmul(a, b)` and `matmul(b, a)` differ in both shape and value. Only ops in `COMMUTATIVE_OPS` (`add`, `mul`, `eq`) are order-independent.

## Specification

```python
def replace_all_uses(graph: Graph, old: str, new: str) -> None: ...
def eliminate_dead_code(graph: Graph) -> Graph: ...
def eliminate_common_subexpressions(graph: Graph) -> Graph: ...
```

### `replace_all_uses(graph, old, new)`

- Raises `GraphError` if `old` or `new` is not in `graph`.
- Modifies `graph` in place, replacing every occurrence of `old` with `new` in `node.inputs` across all nodes in `graph.nodes` and in `graph.outputs`.
- Leaves `graph.nodes` membership unchanged (it does not delete `old`).

### `eliminate_dead_code(graph)`

- Validates `graph` and returns a **new** `Graph` without mutating the input `graph`.
- Marks all nodes reachable by walking backward from `graph.outputs` through `node.inputs`.
- Retains every node that is either live or a non-weight input (`node.op == "input"` and `not node.attrs.get("is_weight", False)`).
- Removes all unreachable compute nodes, unreachable `const` nodes, and unreachable weight inputs (`is_weight=True`).
- Preserves original `nodes` insertion order (and `inputs` order among retained inputs) and `outputs = list(graph.outputs)`. Deep-copies any NumPy array stored in `node.attrs`.

### `eliminate_common_subexpressions(graph)`

- Returns a **new** `Graph` without mutating the input `graph`.
- Walks nodes in topological order, remapping each node's inputs through already-merged aliases before checking for duplicates.
- Never merges `input` nodes.
- Merges `const` nodes whose `_const_key(node)` matches (same dtype, shape, and bytes).
- Merges operation nodes that share the same `op`, the same remapped `inputs` (sorted when `op in COMMUTATIVE_OPS`, exact order otherwise), and the same semantic attributes (`dim`, `keepdim`, `shape`, `dims`, `starts`, `stops`, `steps`, treating lists and tuples identically).
- Rewrites `graph.outputs` through the alias map and runs `eliminate_dead_code` so duplicate nodes and any newly dead nodes are removed.

## Example

Start from an 11-node graph with inputs `a`, `b`, and an unused runtime input `unused`:

- `dead = exp(a)` (unreachable from `out`)
- `s1 = add(a, b)` and `s2 = add(b, a)` (commutative duplicates)
- `d1 = sub(a, b)` and `d2 = sub(b, a)` (non-commutative, must stay distinct)
- `prod = mul(s1, s2)`, `diff_sum = add(d1, d2)`, `out = add(prod, diff_sum)`

On `a = [1.0, 2.0, -1.0]`, `b = [3.0, -0.5, 2.0]`, `unused = [0.0, 0.0, 0.0]`:

1. `eliminate_dead_code(g)` removes `dead` and keeps `unused`, reducing node count from `11` to `10`.
2. `eliminate_common_subexpressions(...)` merges `s2` into `s1` (rewriting `prod` to `mul(s1, s1)`), keeps `d1` and `d2` separate, and removes `s2`, reducing node count from `10` to `9`.
3. `eval_graph` on both the original and optimized graphs returns `[16.0, 2.25, 1.0]`.

## Constraints

- Neither `eliminate_dead_code` nor `eliminate_common_subexpressions` may mutate the input graph.
- Optimized graphs must pass `validate()` and match the original graph's `eval_graph` outputs within `rtol=1e-4`, `atol=1e-6` (exact for `int64` and `bool`).
- Cost tests assert exact upper bounds on the surviving node count after DCE (eliminating entire dead chains and unused weights) and after CSE (merging commutative duplicates, identical constants, and cascading subexpressions).

## Why this matters

Every pass in a compiler pipeline relies on DCE and CSE as cleanup workhorses. PyTorch runs `Graph.eliminate_dead_code` (in `torch/fx/graph.py`) and `fx_graph_cse` (in `torch/_functorch/compile_utils.py`) after tracing and decomposition so duplicated constants, broadcasts, and arithmetic expressions are computed once before operator fusion and memory planning.
