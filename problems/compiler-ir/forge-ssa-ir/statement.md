After this lesson, `forge` can construct, validate, topologically sort, and execute typed Static Single Assignment (SSA) computation graphs over the 25-operation core opset using a NumPy reference interpreter. This is the opening lesson of the `compiler-ir` module.

## What is already in your file

Your file defines the IR vocabulary, data types, and `Graph` container layout:

- `DTYPE_SIZES` and `DTYPE_TO_NP`: map the three supported IR dtype names (`"float32"`, `"int64"`, `"bool"`) to byte widths (`4`, `8`, `1`) and NumPy scalar dtypes (`np.float32`, `np.int64`, `np.bool_`).
- Op sets: `UNARY_OPS`, `BINARY_OPS`, `TERNARY_OPS`, `REDUCE_OPS`, `VIEW_OPS`, `ELEMENTWISE_OPS`, and `ALL_OPS` (all 25 valid `op` strings, including `"input"`, `"const"`, `"matmul"`, and `"contiguous"`).
- `GraphError`: a `ValueError` subclass raised for all structural graph errors.
- `contiguous_strides(shape)` and `TensorType(shape, strides, dtype="float32")`: frozen metadata record with `TensorType.contiguous(shape, dtype)`, `.numel`, `.nbytes`, and `.is_contiguous`.
- `Node(name, op, inputs=(), attrs={}, type=None)`: dataclass holding one SSA value definition.
- `Graph`: already defines `__init__` (initializing `self.nodes: dict[str, Node]`, `self.inputs: list[str]`, and `self.outputs: list[str]`), `node(name)`, `__contains__`, `__len__`, and `clone()`.

Search the file for `forge-ssa-ir` to find the section banner and your eight stubs (`Graph.add_input`, `Graph.add_const`, `Graph.add_node`, `Graph.set_outputs`, `Graph.users`, `Graph.topo_sort`, `Graph.validate`, and `eval_graph`).

## Mental model

In Static Single Assignment (SSA) form, every intermediate tensor is defined once under a unique string `name` and never mutated. Operations reference their operands by producer name (`node.inputs`), forming a directed acyclic graph (DAG) from `input` and `const` sources to `graph.outputs`.

Because nodes can be inserted out of execution order (or manipulated by later compiler passes), execution cannot rely on dictionary insertion order. Instead, `topo_sort` computes an explicit producer-before-consumer schedule, and `validate` checks structural integrity (matching dictionary keys, valid opcodes, valid output names, existing input references, and acyclicity) before `eval_graph` evaluates each node once into a value table `env[name]`.

> [!CHECK Suppose a graph has `x` (an `input`) and `sq = mul(x, x)`, which consumes `x` twice. What should `g.users("x")` return, and what indegree should `sq` have in Kahn's algorithm for `topo_sort`?]
> `g.users("x")` returns `["sq"]` (no duplicate consumer names). In `topo_sort`, `sq` has only one distinct producer (`x`), so its indegree is `1`, not `2`. Counting duplicate edges twice leaves `sq` with indegree `1` after visiting `x` and falsely reports a cycle.

## Specification

Implement the seven methods on `Graph` and the module-level function `eval_graph`.

### Graph construction and queries

```python
class Graph:
    def add_input(
        self,
        name: str,
        shape: tuple[int, ...] | None = None,
        dtype: str = "float32",
        *,
        is_weight: bool = False,
    ) -> Node: ...
    def add_const(self, name: str, value: Any, dtype: str | None = None) -> Node: ...
    def add_node(
        self,
        name: str,
        op: str,
        inputs: tuple[str, ...] | list[str] = (),
        attrs: dict[str, Any] | None = None,
        type: TensorType | None = None,
    ) -> Node: ...
    def set_outputs(self, names: list[str] | tuple[str, ...]) -> None: ...
    def users(self, name: str) -> list[str]: ...
    def topo_sort(self) -> list[str]: ...
    def validate(self) -> None: ...
```

- `add_input(name, shape=None, dtype="float32", *, is_weight=False)`: raises `GraphError` if `name` already exists in `self.nodes` or `dtype` is not in `DTYPE_SIZES`. Creates a `Node` with `op="input"`, `inputs=()`, `attrs={"is_weight": is_weight}`, and `type=TensorType.contiguous(shape, dtype)` when `shape is not None` (else `None`). Stores it in `self.nodes[name]`, appends `name` to `self.inputs`, and returns the node.
- `add_const(name, value, dtype=None)`: raises `GraphError` if `name` already exists or an explicit `dtype` is not in `DTYPE_TO_NP`. When `dtype is None`, infers `"bool"` for Python `bool` or `np.bool_`, and `"int64"` for Python `int` or `np.integer`. For an `np.ndarray`, maps `np.bool_` to `"bool"`, integer subdtypes to `"int64"`, and all other array dtypes to `"float32"`. Floats and Python sequences default to `"float32"`. Converts the value via `arr = np.ascontiguousarray(np.asarray(value, dtype=DTYPE_TO_NP[dtype]))` (note that `np.ascontiguousarray` gives 0-D scalars shape `(1,)`) and stores `arr` in `attrs["value"]`. Sets `type = TensorType.contiguous(arr.shape, dtype)`, registers the node in `self.nodes[name]` without adding it to `self.inputs`, and returns the node.
- `add_node(name, op, inputs=(), attrs=None, type=None)`: raises `GraphError` if `name` already exists or `op` is not in `ALL_OPS`. Stores `inputs=tuple(inputs)` and `attrs=dict(attrs) if attrs is not None else {}` in `self.nodes[name]` and returns the node. Does not require producers in `inputs` to exist yet, so graphs built out of order (or containing cycles for validation tests) can be constructed before `topo_sort` or `validate`.
- `set_outputs(names)`: validates that every name in `names` exists in `self.nodes` (raising `GraphError` without modifying `self.outputs` if any is missing), then sets `self.outputs = list(names)`.
- `users(name)`: raises `GraphError` if `name` is not in `self.nodes`. Returns the names of all nodes whose `inputs` contain `name`, in `self.nodes` insertion order, with no duplicates.
- `topo_sort()`: returns a list of every node name in `self.nodes` such that every producer precedes all of its consumers. Deterministic for a given graph. Raises `GraphError` if any node references a producer not in `self.nodes` or if the graph contains a cycle (including self-loops). Repeated inputs on one node (such as `mul(x, x)`) count as a single dependency edge.
- `validate()`: raises `GraphError` if any entry `(k, n)` in `self.nodes` has `n.name != k` or `n.op not in ALL_OPS`, if any name in `self.outputs` is not in `self.nodes`, or if `topo_sort()` raises `GraphError`.

### Reference interpreter

```python
def eval_graph(graph: Graph, inputs: dict[str, np.ndarray]) -> list[np.ndarray]: ...
```

Validates `graph`, evaluates every node in `topo_sort()` order, and returns `[np.asarray(env[name]) for name in graph.outputs]`.

- `input`: raises `GraphError` if `name` is missing from `inputs`. Converts with `np.asarray(inputs[name])`, casting to `DTYPE_TO_NP[node.type.dtype]` if `node.type is not None`.
- `const`: reads `np.asarray(node.attrs["value"])`.
- **Type promotion:** for binary ops and `where`, operands promote along the total order `bool < int64 < float32`.
- **Unary ops:** `neg` (`-x`) and `relu` (`max(x, 0)`) preserve input dtype. `exp`, `log`, `sqrt`, `rsqrt` ($1 / \sqrt{x}$), `silu` ($x / (1 + e^{-x})$), and `tanh` cast to `float32` and return `float32`.
- **Binary ops:** `add`, `sub`, `mul`, and `pow` promote both operands and apply the operation (keeping `float32` when promoted to `float32`). `div` casts both operands to `float32` and returns `float32`. `gt`, `lt`, and `eq` promote both operands and return `bool`.
- **Ternary op `where`:** evaluates `np.where(cond.astype(bool), a, b)` with `a` and `b` promoted.
- **Reductions (`sum`, `amax`):** read `dim = node.attrs.get("dim", None)` (`int`, tuple of ints, or `None`) and `keepdim = bool(node.attrs.get("keepdim", False))`. `sum` outputs `float32` for `float32` inputs and `int64` for `int64` or `bool` inputs. `amax` preserves input dtype.
- **`matmul`:** casts both operands to `float32` and returns `np.matmul(a, b).astype(np.float32)`.
- **Views and `contiguous`:**
  - `reshape`: reshapes to `node.attrs["shape"]` (supporting `-1`).
  - `permute`: transposes by `node.attrs["dims"]`.
  - `slice`: reads `node.attrs["starts"]`, `node.attrs["stops"]`, and `node.attrs["steps"]`, and indexes by `tuple(slice(s, e, st) for s, e, st in zip(starts, stops, steps))`.
  - `expand`: broadcasts to `node.attrs["shape"]`. Any `-1` entry preserves the corresponding right-aligned source dimension size.
  - `contiguous`: returns `np.ascontiguousarray(x)`.

## Example

Build a five-node graph computing `sum(relu(x * 2.0), dim=-1, keepdim=True)` on `x = [[1.0, -2.0], [0.5, 3.0]]`:

1. `add_input("x", (2, 2), "float32")` and `add_const("scale", 2.0, "float32")`.
2. `add_node("scaled", "mul", ("x", "scale"))`, `add_node("act", "relu", ("scaled",))`, and `add_node("out", "sum", ("act",), {"dim": -1, "keepdim": True})`.
3. `set_outputs(["out"])` and `validate()`.
4. `topo_sort()` returns `["x", "scale", "scaled", "act", "out"]`; `users("x")` is `["scaled"]`, and `users("scaled")` is `["act"]`.
5. `eval_graph(g, {"x": x})` computes `scaled = [[2.0, -4.0], [1.0, 6.0]]`, `act = [[2.0, 0.0], [1.0, 6.0]]`, and returns `[array([[2.0], [7.0]], dtype=float32)]` with shape `(2, 1)`.

## Constraints

- Floating-point outputs are compared with `rtol=1e-4`, `atol=1e-6` (and exact equality for `int64` and `bool`).
- All structural violations raise `GraphError`.
- Keep the exact `Graph` attribute names (`nodes`, `inputs`, `outputs`) and method signatures intact for all later lessons in the chain.

## Why this matters

Every production ML compiler starts from a typed SSA graph IR and an executable reference interpreter. PyTorch's `torch.fx.Graph` and OpenXLA's HLO computation both separate value definitions from mutation so passes can inspect producer-consumer edges (`users`), reorder or fuse nodes safely, and verify every rewrite against an exact oracle (`eval_graph`).
