After this lesson, `forge` can trace graphs with dynamic symbolic dimensions (`SymDim`), enforce PyTorch's `0`/`1` specialization rule (`ShapeEnv`), propagate symbolic shapes across broadcasts, matmuls, reductions, and views (`infer_symbolic_shapes`), and validate runtime tensor shapes against recorded guards (`check_guards`). This lesson builds the symbolic shape engine of the `compiler-ir` module.

## What is already in your file

Your file includes `Graph`, `Node`, `ShapeError`, `UNARY_OPS`, `BINARY_OPS`, `REDUCE_OPS`, and `Graph.topo_sort()`, plus three given class shells for this lesson:

- `Guard(expr, symbol, op, value, rhs_symbol=None)`: frozen dataclass with `.check(bindings: dict[str, int]) -> bool` evaluating `==`, `>=`, `<=`, and `!=` against a flat symbol dictionary.
- `SymDim(symbol=None, coeff=1, const=0)`: frozen dataclass representing `coeff * symbol + const`, with `SymDim.concrete(value)`, `SymDim.is_concrete`, and `__str__`.
- `ShapeEnv`: initialized with `self.guards: list[Guard]`, `self.hints: dict[str, int]`, `self._guard_keys`, and helper `self._add_guard(symbol, op, value, rhs_symbol=None)` that deduplicates and appends `Guard` records.

Search the file for `# ---- Lesson 70: forge-symbolic-shapes ----` (or `forge-symbolic-shapes`) to find the section banner and your eight stubs (`SymDim.eval`, `SymDim.__add__`, `SymDim.__mul__`, `ShapeEnv.bind_dim`, `ShapeEnv.bind_shape`, `ShapeEnv.require_equal`, `infer_symbolic_shapes`, and `check_guards`).

## Mental model

If a compiler specialized every kernel on concrete input shapes like `(2, 8, 16)`, every new batch size or sequence length would trigger a full recompilation. On the other hand, treating every dimension as completely unconstrained breaks static optimization:

- **Why `0` and `1` must specialize.** A dimension of size `1` can broadcast against any other size `N` (with stride `0`), and a dimension of size `0` produces an empty tensor that skips reductions and kernels entirely. Therefore PyTorch's `ShapeEnv` specializes `0` and `1` to concrete integers with equality guards (`s == 0` or `s == 1`), and makes every dimension `>= 2` a symbolic variable guarded by `s >= 2`. Generated code can then assume every symbolic axis is strictly greater than `1` (never empty and never broadcasting) without runtime branches.
- **Why symbolic dimensions still emit equality guards.** When runtime input `x` with symbolic shape `(x_0, x_1, x_2)` multiplies a fixed weight `w` of concrete shape `(16, 32)`, `matmul` requires `x_2 == 16`. That check emits an equality guard `x_2 == 16` and unifies the dimension to concrete `16`, while `x_0` and `x_1` remain free to vary over any integers `>= 2`. Similarly, adding two inputs `a` and `b` of symbolic shapes `(a_0, a_1)` and `(b_0, b_1)` emits `a_0 == b_0` and `a_1 == b_1`.

> [!CHECK You trace `y = matmul(x, w)` with runtime input `x` of shape `(1, 8, 16)` and weight `w` of shape `(16, 32)`. Which runtime shapes for `x` pass `check_guards`: `(1, 64, 16)`, `(2, 64, 16)`, `(1, 1, 16)`, or `(1, 64, 12)`?]
> Only `(1, 64, 16)` passes. Axis `0` specialized to `x_0 == 1`, so `2` fails. Axis `1` became symbolic with guard `x_1 >= 2`, so `64` passes and `1` fails. Axis `2` contracted against weight dim `16`, adding guard `x_2 == 16`, so `12` fails.

## Specification

```python
class SymDim:
    def eval(self, bindings: dict[str, int]) -> int: ...
    def __add__(self, other: int | SymDim) -> SymDim: ...
    def __mul__(self, factor: int) -> SymDim: ...

class ShapeEnv:
    def bind_dim(self, name: str, val: int) -> int | SymDim: ...
    def bind_shape(self, prefix: str, shape: tuple[int, ...]) -> tuple[int | SymDim, ...]: ...
    def require_equal(self, a: int | SymDim, b: int | SymDim) -> int | SymDim: ...

def infer_symbolic_shapes(
    graph: Graph,
    env: ShapeEnv,
) -> dict[str, tuple[int | SymDim, ...]]: ...

def check_guards(
    guards: list[Guard],
    runtime_shapes: dict[str, int] | dict[str, tuple[int, ...]],
) -> bool: ...
```

### `SymDim` methods

- **`eval(bindings)`:** returns `self.const` when `self.is_concrete`. Otherwise looks up `self.symbol` in `bindings` (raising `ShapeError` if missing) and returns `self.coeff * bindings[self.symbol] + self.const`.
- **`__add__(other)`:** adds an `int` offset or another `SymDim`. Adding two concrete dimensions or a concrete and a symbolic dimension combines `const`. Adding two non-concrete `SymDim`s with the same `symbol` sums `coeff` and `const`, collapsing to `SymDim.concrete(const)` if `new_coeff == 0`. Adding two non-concrete `SymDim`s with distinct symbols raises `ShapeError`.
- **`__mul__(factor)`:** raises `ShapeError` if `not isinstance(factor, int)`. If `factor == 0` or `self.is_concrete`, returns `SymDim.concrete(self.const * factor)`. Otherwise returns `SymDim(self.symbol, self.coeff * factor, self.const * factor)`.

### `ShapeEnv` methods

- **`bind_dim(name, val)`:** raises `ShapeError` if `val < 0`. Records `self.hints[name] = int(val)`.
  - If `val == 0`: records guard `name == 0` and returns concrete `0`.
  - If `val == 1`: records guard `name == 1` and returns concrete `1`.
  - If `val >= 2`: records guard `name >= 2` and returns `SymDim(symbol=name, coeff=1, const=0)`.
- **`bind_shape(prefix, shape)`:** binds each axis `i` with `self.bind_dim(f"{prefix}_{i}", d)` and returns the resulting tuple.
- **`require_equal(a, b)`:**
  - Both concrete (`int` or concrete `SymDim`): raises `ShapeError` if unequal, else returns the concrete `int`.
  - One concrete (`c`) and one symbolic `SymDim` (`s`): evaluates `s.eval(self.hints)` and raises `ShapeError` if `!= c`. If `s` is a bare unit symbol (`symbol is not None`, `coeff == 1`, `const == 0`), records guard `s.symbol == c`. Returns `c`.
  - Both symbolic `SymDim`: if `a == b`, returns `a`. Otherwise evaluates both against `self.hints` and raises `ShapeError` if unequal. If both are bare unit symbols (`coeff == 1`, `const == 0`), records symbol-to-symbol guard `_add_guard(a.symbol, "==", 0, rhs_symbol=b.symbol)`. Returns `a`.

### `infer_symbolic_shapes(graph, env)` and `check_guards(guards, runtime_shapes)`

- **`infer_symbolic_shapes(graph, env)`:** validates `graph` and walks `graph.topo_sort()`, returning `dict[node_name, symbolic_shape]`:
  - `input`: requires `node.type is not None` (else `ShapeError`). Keeps concrete `node.type.shape` when `is_weight=True`; calls `env.bind_shape(name, node.type.shape)` when `is_weight=False`.
  - `const`: keeps concrete `node.type.shape`.
  - `UNARY_OPS` and `contiguous`: preserves input symbolic shape.
  - `BINARY_OPS` and `where`: right-aligned symbolic broadcasting (left-pad shorter shape with `1`; if either axis is `1`, take the other; otherwise call `env.require_equal`).
  - `REDUCE_OPS`: `dim=None` gives `(1,) * rank` if `keepdim` else `()`; otherwise replaces reduced axes with `1` if `keepdim` or drops them.
  - `matmul`: calls `env.require_equal(sa[-1], sb[-2])`, symbolically broadcasts `sa[:-2]` and `sb[:-2]`, and returns `(*batch, sa[-2], sb[-1])`.
  - `permute`: reorders input symbolic shape by `attrs["dims"]`.
  - `reshape` and `expand`: if `attrs["sym_shape"]` is present, resolves `(inp_name, axis)` tuples from `sym_shapes`, concrete ints as ints, and `-1` using hint numel `in_numel // known`. Otherwise starts from `node.type.shape` and greedily matches each target dim to an unused `SymDim` from the input whose hint equals that dim.
  - `slice`: if `attrs["sym_stops"]` is present, keeps `sym_shapes[inp_name][axis]` whenever `stop` is `(inp_name, axis)` with `start == 0` and `step == 1`, and computes concrete sliced length from hints otherwise. Without `sym_stops`, returns `node.type.shape`.
- **`check_guards(guards, runtime_shapes)`:** accepts either `{symbol: int}` or `{input_name: shape_tuple}` (expanding each tuple/list `k` to `f"{k}_{i}": int(d)`), and returns `all(g.check(bindings) for g in guards)`.

## Example

Build a 3-node graph: runtime input `x` with shape `(1, 8, 16)` (`is_weight=False`), weight `w` with shape `(16, 32)` (`is_weight=True`), and `y = matmul(x, w)`.

1. `infer_symbolic_shapes(g, env)` returns:
   - `x`: `(1, SymDim("x_1"), SymDim("x_2"))`
   - `w`: `(16, 32)`
   - `y`: `(1, SymDim("x_1"), 32)`
2. `env.guards` contains `x_0 == 1`, `x_1 >= 2`, `x_2 >= 2`, and `x_2 == 16`.
3. `check_guards(env.guards, {"x": (1, 20, 16)})` is `True`.
4. `check_guards(env.guards, {"x": (2, 20, 16)})`, `{"x": (1, 1, 16)}`, and `{"x": (1, 20, 12)}` are all `False`.

## Constraints

- All invalid operations (missing symbol binding, adding distinct symbolic `SymDim`s, non-integer scaling, negative dimensions, mismatched hints in `require_equal`, untyped inputs) must raise `ShapeError`.
- Property tests verify that every runtime shape passing `check_guards` evaluates the graph with matching concrete shapes and that violating any `0`/`1`, `>= 2`, or equality guard causes `check_guards` to return `False`.

## Why this matters

PyTorch 2.15's `ShapeEnv` (`torch/fx/experimental/symbolic_shapes.py`) uses the exact `0`/`1` specialization rule (`val in (0, 1)` -> concrete `0`/`1`, otherwise symbolic with range `[2, oo)`). Without it, dynamic-shape compilation in `torch.compile` would either recompile on every sequence length or emit slow runtime broadcast branches inside every fused GPU kernel.
