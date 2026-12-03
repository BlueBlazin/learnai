For `SymDim`: `eval` returns `self.const` if `self.is_concrete`, else checks `self.symbol in bindings` (raising `ShapeError` if absent) and computes `self.coeff * bindings[self.symbol] + self.const`. For `__add__`, handle `int`, concrete-on-either-side, and equal symbols (collapsing to `SymDim.concrete(...)` when `coeff + other.coeff == 0`), raising `ShapeError` for distinct non-concrete symbols. For `__mul__`, require `isinstance(factor, int)` and collapse to `SymDim.concrete(self.const * factor)` when `factor == 0` or `self.is_concrete`.

---

For `ShapeEnv.bind_dim(name, val)`, raise `ShapeError` if `val < 0`, store `self.hints[name] = int(val)`, then apply PyTorch's 0/1 rule: `0` -> `_add_guard(name, "==", 0)` returning `0`; `1` -> `_add_guard(name, "==", 1)` returning `1`; `>= 2` -> `_add_guard(name, ">=", 2)` returning `SymDim(name, 1, 0)`. `bind_shape(prefix, shape)` calls `bind_dim(f"{prefix}_{i}", d)` for each axis `i`.

---

For `ShapeEnv.require_equal(a, b)`, distinguish three cases:
1. Both concrete: check equal, return the concrete `int`.
2. One concrete `c` and one symbolic `s`: check `s.eval(self.hints) == c`, and if `s` is a bare unit symbol (`coeff == 1, const == 0`), call `_add_guard(s.symbol, "==", c)`; return `c`.
3. Both symbolic: if `a == b`, return `a`; else verify `a.eval(self.hints) == b.eval(self.hints)`, and if both are bare unit symbols, call `_add_guard(a.symbol, "==", 0, rhs_symbol=b.symbol)`; return `a`.

---

In `infer_symbolic_shapes(graph, env)`, validate `graph` and walk `graph.topo_sort()`. Keep concrete `node.type.shape` for `const` and `is_weight=True` inputs, and call `env.bind_shape(name, node.type.shape)` for non-weight inputs. Write a local `_broadcast_sym` helper that right-aligns shapes with `1`s and calls `env.require_equal` whenever neither axis is `1`. In `check_guards(guards, runtime_shapes)`, expand tuple/list entries `{k: (d0, d1, ...)}` into `{f"{k}_{i}": int(d)}` before calling `all(g.check(bindings) for g in guards)`.
