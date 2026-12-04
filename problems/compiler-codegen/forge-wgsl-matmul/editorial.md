## The idea

A naive GEMM reloads every element of `A` ($N$ times) and `B` ($M$ times) from global memory. Tiling both matrices into `16x16` `var<workgroup>` shared-memory tiles reduces global reads by `16x`, and fusing the elementwise epilogue directly onto each thread's register accumulator `acc` eliminates the separate global write and read of the intermediate `[M, N]` product:

1. **Unified 2-D / 3-D / 4-D strided geometry (`_matmul_geometry`).** Every matmul lowers to `(M, N, K, batch_count, h_count, a_spec, b_spec)` where each spec carries `(off, s0, s1, row_stride, col_stride)`. Linear layers with 3-D/4-D contiguous activations and 2-D weights flatten their leading batch dims into `M`; batched attention matmuls (`Q @ K^T`, `P @ V`) map `(batch, head)` onto `workgroup_id.z` via `b_idx = wid.z / h_count` and `h_idx = wid.z % h_count`. Indexing with `row_stride` and `col_stride` handles transposed and permuted operands with zero copy kernels.
2. **Double-barrier uniform `16x16` tile loop.** Every thread in the `16x16` workgroup participates in all `ceil(K / 16)` loop iterations so both `workgroupBarrier()` calls stay in uniform control flow. Out-of-bounds threads write `0.0` into `tile_a` and `tile_b` so partial edge tiles along `M`, `N`, or `K` never accumulate stale shared memory.
3. **Register-resident epilogue DAG.** Once the `ti` loop finishes, each in-bounds thread (`row < M && col < N`) holds its exact `C[wid.z, row, col]` value in register `acc`. Binding `expr_map[mm_name] = "acc"` lets `_wgsl_op_expr` emit arbitrary bias adds, scaling, causal masks, activations (`silu`, `relu`, `tanh`), and residual adds before writing the final result to `arena[params.out_off + idx]`.

## Reference solution (Python)

```python
def _extract_matmul_and_epilogue(kernel: FusedKernel) -> tuple[str, list[str]]:
    if not kernel.nodes or kernel.node_map[kernel.nodes[0]].op != "matmul":
        raise GraphError(f"matmul kernel {kernel.name!r} must start with matmul")
    return kernel.nodes[0], list(kernel.nodes[1:])
```

`emit_matmul_wgsl` declares the 14 matmul geometry fields in `Params` followed by dynamic view fields for `epilogue_ext` and output offsets, emits `tile_a` and `tile_b` (`256` `f32` elements each), emits the double-barrier `16x16` tiled GEMM loop using `fma`, and emits the guarded register epilogue using `_wgsl_op_expr`. `pack_matmul_params` packs `[m, n, k, h_count, *a_spec, *b_spec]`, epilogue operand views, and output element offsets padded to 16 bytes, and returns grid `(ceil(N / 16), ceil(M / 16), batch_count)`.

## Common mistakes

- **Swapping `gx` and `gy` in the dispatch grid** (`swapped_gx_gy`): launches `(ceil(M / 16), ceil(N / 16), gz)` instead of `(ceil(N / 16), ceil(M / 16), gz)`, passing square matrices while clipping columns on rectangular matrices.
- **Skipping zero-padding on out-of-bounds tile loads** (`no_zero_pad_oob`): leaves stale values from prior `K` tiles in `tile_a` / `tile_b` whenever `M`, `N`, or `K` is not a multiple of 16.
- **Omitting the second `workgroupBarrier()`** (`missing_second_barrier`): creates a write-after-read race when fast threads load the next `K` tile into shared memory while slower threads are still finishing the `kk` loop.
- **Hardcoding row-major `B` indexing** (`ignores_b_strides`): ignores `params.b_rs` and `params.b_cs`, breaking transposed linear weights (`permute(1, 0)`) and permuted `K^T` in attention.
- **Hardcoding `gz = 1`** (`drops_batch_z`): computes only slice `0` of 3-D and 4-D batched matmuls.
- **Skipping epilogue emission** (`missing_epilogue_emit`): writes raw `acc` to `arena`, dropping fused bias, activation, causal mask, and residual add ops.

## Complexity

For a batched GEMM of `batch_count` slices of shape `(M, K) @ (K, N)`:

- FLOPs: $2 \cdot \text{batch\_count} \cdot M \cdot N \cdot K$ (plus $O(\text{batch\_count} \cdot M \cdot N)$ for the fused epilogue).
- Global memory loads per workgroup: $\lceil K / 16 \rceil \cdot 2 \cdot 256$ floats instead of $16 \times$ more for a naive GEMM.
- Shared memory per workgroup: `2 * 16 * 16 * 4 = 2,048` bytes, well within WebGPU's 16 KB portable `max-compute-workgroup-storage-size` minimum.

## In the wild

Live benchmarks on `wgpu` 0.33.0 (Apple M1 Max, `docs/research/compilers-and-kernels-technical.md` section 4.3) showed `16x16` tiled WGSL GEMM reaching `314.6 GFLOP/s` (`1.70x` over naive `16x16` global loads) at `1024^3`, and 2-D `4x4` register-blocked `vec4<f32>` GEMM reaching `1,649.7 GFLOP/s` (`8.93x` over naive). Production ML compilers such as TorchInductor (`torch/_inductor/codegen/triton.py` matmul templates) and CUTLASS (epilogue visitor trees) separate the mainloop GEMM accumulator from an arbitrary fused epilogue DAG so bias, activation, masking, and residual adds never touch HBM between ops.

**The same.** Both `forge` and TorchInductor/CUTLASS keep the GEMM accumulator in thread registers, evaluate fused epilogue ops before the final store, and support strided/transposed operands without inserting copy kernels.

**Different.** Production GEMM templates add 2-D thread-coarsened register blocking, vectorized `vec4` loads, software pipelining, and hardware Tensor Core `mma` instructions, whereas `forge` emits a portable `16x16` WGSL template that compiles cleanly across Metal, Vulkan, and DX12.
