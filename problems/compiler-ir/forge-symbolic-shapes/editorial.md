## The idea

Dynamic-shape compilation requires knowing which dimensions may vary at runtime and which invariants the compiled kernels assume. PyTorch's `ShapeEnv` solves this with three rules:

1. **`0`/`1` specialization (`bind_dim`).** Dimensions of size `0` (empty tensors) and `1` (broadcastable axes) change control flow and stride semantics, so they specialize to concrete integers guarded by `s == 0` and `s == 1`. Any dimension `>= 2` becomes a symbolic `SymDim` guarded by `s >= 2`, guaranteeing non-empty, non-broadcasting extents inside compiled kernels.
2. **Constraint propagation (`require_equal` + `infer_symbolic_shapes`).** Runtime inputs (`is_weight=False`) get symbolic shapes via `bind_shape`, while immutable weights and constants keep concrete shapes. Whenever an operation constrains two dimensions to match (broadcasting two non-1 axes or contracting `matmul` inner dimensions), `require_equal` verifies compatibility on the example hints and records either a concrete guard (`s == k`) or a symbol-to-symbol guard (`s1 == s2`).
3. **Runtime guard validation (`check_guards`).** Before reusing a cached compiled artifact on new runtime tensor shapes, `check_guards` flattens `{input_name: shape_tuple}` into `{f"{input_name}_{i}": dim}` and checks every recorded `Guard`. If all pass, the compiled graph runs with zero recompilation; if any fails, the compiler retraces.

## Reference solution (Python)

```python
class ShapeEnv:
    def bind_dim(self, name: str, val: int) -> int | SymDim:
        if val < 0:
            raise ShapeError(f"negative dimension {val} for {name!r}")
        self.hints[name] = int(val)
        if val == 0:
            self._add_guard(name, "==", 0)
            return 0
        if val == 1:
            self._add_guard(name, "==", 1)
            return 1
        self._add_guard(name, ">=", 2)
        return SymDim(symbol=name, coeff=1, const=0)
```

`SymDim` implements linear arithmetic (`coeff * symbol + const`), collapsing zero coefficients to `SymDim.concrete` and rejecting sums of distinct symbols with `ShapeError`. `ShapeEnv.require_equal` handles concrete-concrete, concrete-symbolic, and symbolic-symbolic unifications, emitting deduplicated guards via `_add_guard`. `infer_symbolic_shapes` walks `graph.topo_sort()`, applying symbolic broadcasting for binary/`where`/batched-`matmul` ops, axis preservation for reductions and permutes, and `sym_shape`/`sym_stops` resolution for views. `check_guards` expands tuple/list entries and evaluates `all(g.check(bindings) for g in guards)`.

## Common mistakes

- **Skipping `0`/`1` specialization** (`no_zero_one_specialization`): leaves size-1 broadcast axes symbolic, so compiled kernels cannot specialize on broadcasting or empty tensors and guards fail to reject changing size `1` to `2`.
- **Omitting the `>= 2` guard** (`missing_ge2_guard`): allows a runtime size of `1` or `0` to hit a kernel compiled under the assumption that the axis does not broadcast and is non-empty.
- **Binding static weights symbolically** (`binds_weights_symbolically`): treats fixed parameter shapes as dynamic, losing concrete output dimensions and missing contraction guards like `x_2 == 16`.
- **Checking hints without emitting equality guards** (`missing_equality_guard`): passes during tracing on example shapes but silently accepts incompatible shapes (such as `a_0 != b_0` or `x_2 != 16`) at runtime.
- **Allowing addition of distinct symbols** (`symdim_add_ignores_distinct_symbols`): corrupts symbolic expressions when two unrelated dimensions are added instead of raising `ShapeError`.
- **Forgetting to expand shape tuples in `check_guards`** (`check_guards_ignores_tuples`): looks up `x_0` in `{"x": (1, 20, 16)}` and returns `False` for every valid tensor-shape call.

## Complexity

`SymDim` arithmetic and `ShapeEnv` dim/equality checks run in $O(1)$ time. `infer_symbolic_shapes` runs in $O(V \cdot r_{\max})$ time over $V$ graph nodes of max rank $r_{\max}$, and `check_guards` runs in $O(|G|)$ time over $|G|$ recorded guards.

## In the wild

PyTorch 2.15 implements `ShapeEnv` in `torch/fx/experimental/symbolic_shapes.py` (`create_symintnode` at line 5474, `create_symbol` starting at line 5802, and `specialize_zero_one` around lines 5913 to 6014).

**The same.** When `specialize_zero_one=True` (the default in `torch.compile`), PyTorch returns concrete `0` or `1` with equality guards for sizes `0` and `1`, creates a symbolic `SymInt` with value range `VR[2, int_oo]` (`s >= 2`) for sizes `>= 2`, keeps static parameter shapes concrete, and emits equality guards whenever operations constrain two dimensions to match.

**Different.** PyTorch's `ShapeEnv` uses full SymPy expressions, tracks integer `ValueRanges` (`[lower, upper]`), supports multi-variable expressions (`s0 * s1`), and compiles guards into fast C++ guard functions in TorchDynamo (`torch/_dynamo/guards.py`), whereas `forge` keeps expressions to single-variable affine `SymDim`s for clarity.
