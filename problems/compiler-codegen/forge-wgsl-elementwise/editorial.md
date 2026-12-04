## The idea

Every elementwise `FusedKernel` computes an arbitrary DAG of scalar operations over a single output shape `kernel.output_shape`. Lowering it to WebGPU requires keeping four pieces in exact lockstep:

1. **Single-arena 3-binding contract.** WebGPU (`wgpu` 0.33.0) rejects binding disjoint slices of one `GPUBuffer` as mixed `read` and `read_write` in the same dispatch. By binding one `var<storage, read_write> arena: array<f32>` at binding 0 and one `var<storage, read> weights: array<f32>` at binding 1, a kernel can read arbitrarily many activations and weights and write arbitrarily many fused outputs while staying far below the portable 8-storage-buffer limit.
2. **16-byte-aligned uniform parameter layout.** WGSL's `uniform` address space requires 16-byte array strides and rejects `array<u32, N>`. Both `emit_elementwise_wgsl` and `pack_elementwise_params` walk `["numel"]`, `_ordered_external_operands(kernel)` (via `_view_axis_plan` / `_dynamic_view_wgsl` / `_pack_dynamic_view_u32s`), and `kernel.outputs` in the exact same deterministic order, converting byte offsets to `f32` element offsets (`byte_off // 4`) and padding the struct and byte buffer to a multiple of 4 `u32` words (16 bytes).
3. **WGSL semantic traps.** WGSL `select(false_val, true_val, cond)` reverses the branch order of Python/NumPy `where(cond, true_val, false_val)`. WGSL `pow(a, b)` is undefined for negative `a`, and `tanh` can return NaN on extreme magnitudes on Metal, so `_wgsl_op_expr` routes them through `forge_pow` and `forge_tanh` in `_WGSL_MATH_HELPERS`.
4. **Tail thread bounds guard.** Dispatching `ceil(numel / 256)` workgroups of 256 threads creates up to 255 trailing threads beyond `numel`; checking `if (idx >= params.numel) { return; }` prevents them from corrupting neighboring activation slots in the shared arena.

## Reference solution (Python)

```python
def _wgsl_op_expr(node: Node, expr_map: dict[str, str]) -> str:
    op = node.op
    if op == "contiguous":
        return expr_map[node.inputs[0]]
    if op in UNARY_OPS:
        x = expr_map[node.inputs[0]]
        if op == "neg":
            return f"(-({x}))"
        if op == "exp":
            return f"exp({x})"
        if op == "log":
            return f"log({x})"
        if op == "sqrt":
            return f"sqrt({x})"
        if op == "rsqrt":
            return f"forge_rsqrt({x})"
        if op == "silu":
            return f"forge_silu({x})"
        if op == "relu":
            return f"forge_relu({x})"
        if op == "tanh":
            return f"forge_tanh({x})"
    if op in BINARY_OPS:
        a = expr_map[node.inputs[0]]
        b = expr_map[node.inputs[1]]
        if op == "add":
            return f"({a} + {b})"
        if op == "sub":
            return f"({a} - {b})"
        if op == "mul":
            return f"({a} * {b})"
        if op == "div":
            return f"({a} / {b})"
        if op == "pow":
            return f"forge_pow({a}, {b})"
        if op == "gt":
            return f"({a} > {b})"
        if op == "lt":
            return f"({a} < {b})"
        if op == "eq":
            return f"({a} == {b})"
    if op == "where":
        c = expr_map[node.inputs[0]]
        a = expr_map[node.inputs[1]]
        b = expr_map[node.inputs[2]]
        return f"select({b}, {a}, {c})"
    raise GraphError(f"unsupported WGSL elementwise op {op!r}")
```

`emit_elementwise_wgsl` walks external operands, constants, internal SSA nodes, and outputs to emit the `Params` struct and `main` body. `pack_elementwise_params` packs the matching `u32` words and ceiling workgroup count. `run_wgsl_kernel` uploads the three buffers, compiles the pipeline with `_create_forge_layouts`, dispatches one compute pass, and reads back `arena_buf`.

## Common mistakes

- **Swapping `select` arguments** (`swapped_where_select`): writing `select(a, b, c)` instead of `select(b, a, c)` inverts every `where` branch on the GPU.
- **Using raw WGSL `pow(a, b)`** (`raw_pow_nan_negative`): produces `NaN` whenever `a < 0` is squared (such as `x.pow(2)` in RMSNorm).
- **Packing raw byte offsets instead of element offsets** (`byte_offsets_not_elem`): indexes `arena: array<f32>` at `4x` the intended address, reading zeros or corrupting unrelated arena slots.
- **Omitting 16-byte uniform padding** (`no_uniform_padding`): violates WebGPU uniform buffer size alignment when the field count is not a multiple of 4.
- **Omitting `if (idx >= params.numel) { return; }`** (`missing_bounds_guard`): trailing threads in the final workgroup overwrite neighboring tensors packed after the output in `arena`.
- **Floor-dividing `numel // 256` for workgroups** (`wrong_workgroup_count`): leaves the final `numel % 256` elements uncomputed.

## Complexity

Codegen and parameter packing run in $O(|V| + |E|)$ time where $|V|$ and $|E|$ are the nodes and edges of `kernel`. GPU execution performs one dispatch of $\lceil N / 256 \rceil$ workgroups with $O(N)$ memory reads and writes across the fused kernel inputs and outputs (eliminating all intermediate DRAM traffic).

## In the wild

Live validation on `wgpu` 0.33.0 (backed by `wgpu-core` and `naga`, following the W3C WebGPU specification) confirmed two rules that also govern production WebGPU ML runtimes like ONNX Runtime Web and WebLLM:

1. Mixing `STORAGE_READ_ONLY` and `STORAGE_READ_WRITE` views of the same `GPUBuffer` inside a single compute dispatch raises a `GPUValidationError`, even on disjoint 256-byte-aligned sub-ranges.
2. `naga` rejects `array<u32, N>` inside `var<uniform>` because the uniform address space requires 16-byte array strides; flat scalar fields or `array<vec4<u32>, N>` are required.

**The same.** Both `forge` and production WebGPU ML compilers use a small fixed bind-group layout, pass dynamic tensor offsets and strides via 16-byte-aligned uniform structs, and keep intermediate fused values in thread registers.

**Different.** Production engines add `vec4<f32>` vectorized loads/stores for aligned contiguous dimensions and persistent shader pipeline caches across runs (which `forge` adds in `forge-arena-runtime`).
