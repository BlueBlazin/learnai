After this lesson, `forge` wraps any traceable PyTorch `nn.Module` in a `torch.compile`-style callable (`forge.compile`) that traces on first call, runs the full optimization and fusion pipeline, records symbolic `ShapeEnv` guards, reuses cached weights and shaders across dynamic runtime shapes that satisfy those guards, and recompiles only when a guard fails.

## What is already in your file

Your file includes `TensorType`, `Graph`, `Guard`, `ShapeEnv`, `from_fx`, `infer_types`, `eliminate_common_subexpressions`, `eliminate_dead_code`, `simplify_algebra`, `fold_views`, `infer_symbolic_shapes`, `check_guards`, `build_fused_plan`, `ArenaRuntime`, `CompiledGraph`, and four given definitions for this lesson:

- `CompileStats`: dataclass tracking `compiles`, `cache_hits`, and `guard_failures` (all initialized to `0`).
- `_CacheEntry`: dataclass holding `guards`, `base_graph`, `input_names`, `weights`, `weights_buf`, `weight_offsets`, `weight_bytes`, `arena_buf`, and `by_shape: dict[tuple[tuple[int, ...], ...], CompiledGraph]`.
- `_respecialize_graph_shapes(base_graph, runtime_shapes) -> Graph`: clones `base_graph`, substitutes new concrete input shapes and symbolic `reshape`/`expand`/`slice` attributes, clears stale view metadata, and re-runs `fold_views(infer_types(g))`.
- `CompiledModule.__init__(self, module, *, runtime=None, assume_finite=False)`: stores `self.module`, `self.runtime` (defaulting to a new `ArenaRuntime()`), `self.assume_finite`, `self.stats = CompileStats()`, `self._entries: list[_CacheEntry] = []`, and `self.last_compiled: CompiledGraph | None = None`.

Search the file for `# ---- Lesson 210: forge-torch-compile` to find your four stubs (`optimize_graph`, `CompiledModule._compile_for_inputs`, `CompiledModule.__call__`, and `compile`).

## Mental model

A graph compiler cannot afford to re-trace `torch.fx` or re-upload weights every time a batch size `B` or sequence length `T` changes. Yet it cannot blindly reuse a compiled plan for every shape either: PyTorch's `0`/`1` specialization rule (`ShapeEnv`) treats dimensions of size `0` or `1` differently from dimensions `>= 2` because size-1 axes broadcast and collapse out of contiguity checks.

`CompiledModule` solves this with a two-level cache keyed by symbolic guards:

1. **Outer cache (`self._entries`):** Each `_CacheEntry` holds one traced, optimized `base_graph`, its `ShapeEnv` guards (such as `x_0 >= 2`, `x_1 >= 2`, `x_2 == 32`), and the uploaded `weights_buf` plus a reusable `arena_buf`.
2. **Inner shape table (`entry.by_shape`):** Maps concrete runtime `shape_key` tuples to `CompiledGraph` artifacts built from `base_graph`.

When `compiled(*args)` is called:

| case | what happens | stats change |
|---|---|---|
| First call (`self._entries` empty) | Trace with `from_fx`, optimize, infer guards, fuse, compile, upload weights, append entry | `compiles += 1` |
| Guard hit + exact `shape_key` in `by_shape` | Dispatch cached `CompiledGraph` directly | `cache_hits += 1` |
| Guard hit + new dynamic `shape_key` (e.g. `T: 16 -> 24`) | Call `_respecialize_graph_shapes`, fuse, call `runtime.compile_plan` reusing `weights_buf` and `arena_buf` (0 new shader pipelines!) | `cache_hits += 1` |
| Guard miss (e.g. `B: 2 -> 1` breaks `x_0 >= 2`) | Trace and compile a new `_CacheEntry` for the new specialization regime | `guard_failures += 1`, `compiles += 1` |

When a larger dynamic shape forces `ArenaRuntime.compile_plan` to allocate a bigger `arena_buf`, updating `matched_entry.arena_buf = compiled.arena_buf` ensures subsequent calls reuse that larger workspace instead of reallocating again.

> [!CHECK A SwiGLU module with hidden dimension 32 is first called with shape `(2, 16, 32)`, then `(3, 24, 32)`, then `(1, 16, 32)`. Which call triggers a guard failure, and why does `(3, 24, 32)` compile zero new WGSL pipelines?]
> Call 1 records guards `x_0 >= 2`, `x_1 >= 2`, `x_2 >= 2`, and `x_2 == 32`. Call 2 (`(3, 24, 32)`) satisfies every guard, so it hits the outer cache, respecializes shapes and uniform parameters without re-tracing, and hits `ArenaRuntime`'s pipeline cache (`0` new WGSL shaders) because tensor sizes live in uniform params rather than shader source. Call 3 (`(1, 16, 32)`) violates `x_0 >= 2`, triggering a guard failure and compiling a second `_CacheEntry` specialized for `B == 1`.

## Specification

```python
def optimize_graph(graph: Graph, *, assume_finite: bool = False) -> Graph: ...

class CompiledModule:
    def _compile_for_inputs(self, example_tensors: tuple[torch.Tensor, ...]) -> _CacheEntry: ...
    def __call__(self, *args: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]: ...

def compile(
    module: nn.Module,
    *,
    runtime: ArenaRuntime | None = None,
    assume_finite: bool = False,
) -> CompiledModule: ...
```

### `optimize_graph(graph, *, assume_finite=False)`

- Clone `graph` so the caller's graph is not modified in place.
- Run the frontend pass pipeline in order:
  1. `infer_types`
  2. `eliminate_common_subexpressions`
  3. `eliminate_dead_code`
  4. `simplify_algebra(..., assume_finite=assume_finite)`
  5. `fold_views`
  6. `infer_types`
- Return the resulting typed, optimized `Graph`.

### `CompiledModule._compile_for_inputs(self, example_tensors)`

- Lower `self.module` on `example_tensors` via `raw_graph, weights = from_fx(self.module, example_tensors)`.
- Run `opt_graph = optimize_graph(raw_graph, assume_finite=self.assume_finite)`.
- Create `env = ShapeEnv()` and run `infer_symbolic_shapes(opt_graph, env)`.
- Build `plan = build_fused_plan(opt_graph)` and compile `compiled = self.runtime.compile_plan(plan, weights)`.
- Collect `input_names = tuple(inp for inp in opt_graph.inputs if not opt_graph.nodes[inp].attrs.get("is_weight", False))` and `shape_key = tuple(tuple(int(d) for d in t.shape) for t in example_tensors)`.
- Construct `_CacheEntry` with `guards=list(env.guards)`, `base_graph=opt_graph`, `input_names=input_names`, `weights=weights`, `weights_buf=compiled.weights_buf`, `weight_offsets=compiled.weight_offsets`, `weight_bytes=compiled.weight_bytes`, `arena_buf=compiled.arena_buf`, and `by_shape={shape_key: compiled}`.
- Append `entry` to `self._entries`, increment `self.stats.compiles` by `1`, and return `entry`.

### `CompiledModule.__call__(self, *args)`

- Compute `shape_key = tuple(tuple(int(d) for d in t.shape) for t in args)`.
- Search `self._entries` in order for the first `entry` where `len(entry.input_names) == len(args)` and `check_guards(entry.guards, dict(zip(entry.input_names, shape_key)))` is `True`.
- If a `matched_entry` is found:
  - Increment `self.stats.cache_hits` by `1`.
  - Look up `compiled = matched_entry.by_shape.get(shape_key)`.
  - If `compiled is None`, respecialize `spec_graph = _respecialize_graph_shapes(matched_entry.base_graph, dict(zip(matched_entry.input_names, shape_key)))`, build `spec_plan = build_fused_plan(spec_graph)`, compile via `self.runtime.compile_plan(spec_plan, weights_buf=matched_entry.weights_buf, weight_offsets=matched_entry.weight_offsets, weight_bytes=matched_entry.weight_bytes, arena_buf=matched_entry.arena_buf)`, update `matched_entry.arena_buf = compiled.arena_buf` if it changed, and store `matched_entry.by_shape[shape_key] = compiled`.
- Otherwise (no matching entry):
  - If `self._entries` is non-empty, increment `self.stats.guard_failures` by `1`.
  - Call `matched_entry = self._compile_for_inputs(args)` and take `compiled = matched_entry.by_shape[shape_key]`.
- Set `self.last_compiled = compiled`.
- Convert each argument tensor to contiguous `float32` NumPy (`np.ascontiguousarray(t.detach().cpu().numpy(), dtype=np.float32)`), execute `outputs = self.runtime.run(compiled, np_inputs)`, wrap each result with `torch.from_numpy(arr)`, and return `tensors[0]` when `len(tensors) == 1` or `tensors` (a tuple) when there are multiple outputs.

### `compile(module, *, runtime=None, assume_finite=False)`

- Return `CompiledModule(module, runtime=runtime, assume_finite=assume_finite)`.

## Example

Consider a SwiGLU block (`w1: 32 -> 64`, `w2: 32 -> 64`, `w3: 64 -> 32`, `w3(F.silu(w1(x)) * w2(x))`), seeded with `torch.manual_seed(8)` and wrapped via `compiled = forge.compile(mod)`:

1. Call `y1 = compiled(x1)` with `x1` of shape `(2, 16, 32)`: traces and records 4 guards (`x_0 >= 2`, `x_1 >= 2`, `x_2 >= 2`, `x_2 == 32`). Stats become `compiles = 1, cache_hits = 0, guard_failures = 0`, `runtime.stats.pipelines_compiled = 3`. Output matches PyTorch to `2.98e-7` (`y1[0, 0, :4] = [-0.104955, 0.178910, -0.052152, 0.093303]`).
2. Call `y2 = compiled(x2)` with `x2` of shape `(3, 24, 32)`: all 4 guards hold. Stats become `compiles = 1, cache_hits = 1, guard_failures = 0`, `pipelines_compiled` stays `3` (`0` new shaders), `weights_buf` is reused, and output matches PyTorch to `1.79e-7`.
3. Call `y3 = compiled(x3)` with `x3` of shape `(1, 16, 32)`: `x_0 >= 2` fails. Stats become `compiles = 2, cache_hits = 1, guard_failures = 1`, and output matches PyTorch to `1.19e-7`.

## Constraints

- `optimize_graph` and the guard/cache state machine (using a mock WebGPU device) are tested on CPU (`requires="cpu"`). Live GPU execution runs under `requires="webgpu"`.
- GPU outputs must match PyTorch `float32` within `rtol=1e-4, atol=1e-4`.
- Cost checks require `0` extra `compiles`, `0` `guard_failures`, `0` new shader pipelines, and reused `weights_buf` when runtime shapes satisfy existing guards, plus `0` redundant arena allocations after `matched_entry.arena_buf` grows.

## Why this matters

This guard-and-cache dispatch loop is the exact frontend architecture of `torch.compile` (TorchDynamo). In PyTorch 2.15, `GuardBuilder` and `CheckFunctionManager` (`torch/_dynamo/guards.py`) compile `ShapeEnv` constraints (`torch/fx/experimental/symbolic_shapes.py`) into fast C++ guard checks so dynamic batch and sequence lengths execute compiled artifacts without re-tracing Python, while shape regime changes (`0`/`1` vs `>= 2`) trigger clean, sound recompilation.
