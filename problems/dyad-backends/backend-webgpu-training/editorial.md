## The idea

Three flat-position WGSL kernels complete `WebGPUDevice` and unlock unmodified `nabla` training on the GPU:

1. **`take` (`_wgsl_take_source`, `WebGPUDevice.take`).** Reuses `_pack_strided_meta(dst.shape, (dst, positions))` and decodes `pd` and `pp` right to left in one thread per output element, writing `O[pd] = S[u32(P[pp])]`. Passing `(src_buffer, positions.buffer)` as `read_buffers` to `_dispatch` snapshots aliased buffers on the GPU automatically.
2. **`put` (`_wgsl_put_source`, `WebGPUDevice.put`).** Reuses `_pack_strided_meta(positions.shape, (positions, src))` and writes `O[u32(P[pp])] = S[ps]`. For duplicate positions, `dyad`'s `put` contract allows any written value to survive, matching PyTorch's undefined-order scatter.
3. **`put_add` (`_wgsl_put_add_source`, `WebGPUDevice.put_add`).** Repeated indices happen on every backward pass through an embedding table, so updates must be atomic:
   - `dd.int64` (`i32`): `array<atomic<i32>>` with `atomicAdd(&O[dst_idx], val)`.
   - `dd.bool` (`u32`): `array<atomic<u32>>` with `atomicOr(&O[dst_idx], val)` (logical OR).
   - `dd.float32`: `array<atomic<u32>>` with a compare-and-swap (CAS) loop: `atomicLoad`, `bitcast<f32>` addition, `bitcast<u32>`, and `atomicCompareExchangeWeak(&O[dst_idx], old_bits, new_bits)` until `res.exchanged` is true.
4. **`train_rnn_on_device`.** Wires unmodified `nabla.RNNLanguageModel`, `nabla.Adam`, and `nabla.train_truncated_bptt` onto `dd.device(device)` in `dd.float32`, proving that the device abstraction isolates `nabla` completely from the hardware backend.

## Reference solution (Python)

```python
def _wgsl_put_add_source(dtype):
    src_t = _WGPU_TYPE[dtype]
    if dtype is dd.int64:
        dst_decl = "array<atomic<i32>>"
        update = "atomicAdd(&O[dst_idx], val);"
    elif dtype is dd.bool:
        dst_decl = "array<atomic<u32>>"
        update = "atomicOr(&O[dst_idx], val);"
    else:
        dst_decl = "array<atomic<u32>>"
        update = """loop {
        let old_bits = atomicLoad(&O[dst_idx]);
        let new_bits = bitcast<u32>(bitcast<f32>(old_bits) + val);
        let res = atomicCompareExchangeWeak(&O[dst_idx], old_bits, new_bits);
        if (res.exchanged) { break; }
    }"""
    ...
```

```python
def train_rnn_on_device(
    sequence,
    vocab_size,
    embed_dim=8,
    hidden_dim=16,
    *,
    steps=25,
    lr=0.08,
    max_grad_norm=5.0,
    seed=0,
    device="webgpu",
):
    dev = dd.device(device)
    rng = random.Random(seed)
    model = nb.RNNLanguageModel(
        vocab_size, embed_dim, hidden_dim, generator=rng, dtype=dd.float32, device=dev
    )
    opt = nb.Adam(model.parameters(), lr=lr)
    tokens = dd.tensor([sequence[:-1]], dtype=dd.int64, device=dev)
    targets = dd.tensor([sequence[1:]], dtype=dd.int64, device=dev)
    chunks = [(tokens, targets)] * steps
    losses, _ = nb.train_truncated_bptt(
        model, chunks, opt, max_grad_norm=max_grad_norm, dtype=dd.float32, device=dev
    )
    return model, losses
```

## Common mistakes

- **Non-atomic `O[dst_idx] = O[dst_idx] + val` for `float32` `put_add`** (`put_add_non_atomic_f32_race`): drops colliding updates under thread contention, corrupting both stress tests and embedding gradients during training.
- **Non-atomic `O[dst_idx] = O[dst_idx] + val` for `int64` `put_add`** (`put_add_non_atomic_i32_race`): loses increments when threads collide on the same slot.
- **Overwriting `O[dst_idx]` with `atomicStore` instead of `atomicOr` for `bool` `put_add`** (`put_add_bool_overwrites`): lets a colliding `False` erase a `True` instead of computing logical OR.
- **Ignoring `M.pos_off` in `_wgsl_take_source`** (`take_ignores_pos_offset`): reads flat positions from index `0` instead of the sliced `positions` offset.
- **Ignoring `M.src_off` in `_wgsl_put_source`** (`put_ignores_src_offset`): scatters values starting at index `0` instead of the sliced `src` offset.
- **Skipping `_get_pipeline` in `WebGPUDevice.take`** (`take_not_cached`): recompiles the gather shader on every call.
- **Hard-coding `device="numpy"` inside `train_rnn_on_device`** (`train_rnn_runs_on_numpy`): leaves parameters on `"numpy"` and executes zero GPU dispatches.
- **Forgetting to shift targets by one (`sequence[:-1]` vs `sequence[1:]`)** (`train_rnn_uses_wrong_targets`): trains the RNN to copy the current token instead of predicting the next token, diverging from `"numpy"` from step 0.
- **Importing a forbidden library** (`uses_torch`): violates the backend constraint.

## Complexity and readbacks

- **`take` and `put`:** launch $\lceil N / 64 \rceil$ workgroups in $O(\text{ndim})$ per thread with `0` readbacks.
- **`put_add`:** launches $\lceil N / 64 \rceil$ workgroups; under $C$ concurrent threads colliding on one `f32` slot, the CAS loop serializes those $C$ updates in $O(C)$ retries per slot with zero lost updates.
- **Readback accounting:** `table[tok]` triggers `2` readbacks (from `dyad`'s bounds check on `tok`), and each training step triggers one readback for `loss.item()` plus one per parameter tensor for `clip_grad_norm_`, while thousands of forward, backward, and Adam compute dispatches run asynchronously on the GPU.

## In the wild

The W3C WGSL 1.0 specification defines atomic operations only on `atomic<u32>` and `atomic<i32>`, so WebGPU ML runtimes (including ONNX Runtime Web, Burn, and WebGPU ports of llama.cpp) implement `f32` atomic scatter-add with the exact same `atomicCompareExchangeWeak` + `bitcast<u32>`/`bitcast<f32>` loop you wrote here. In PyTorch's CUDA backend (`aten/src/ATen/native/cuda/ScatterGatherKernel.cu` via `ReduceAdd` / `fastAtomicAdd` and `aten/src/ATen/native/cuda/Indexing.cu`), `scatter_add_` and `index_add_` also rely on atomic accumulation and explicitly mark themselves non-deterministic (because floating-point addition order depends on warp scheduling), which is also why PyTorch offers deterministic sort-then-reduce paths when exact bitwise reproducibility is required.

**The same.** Both `WebGPUDevice` and PyTorch separate autograd and module code completely from hardware kernels, use atomic accumulation for `scatter_add_`/`index_add_` (including embedding backward), and stall the host only when an operation synchronizes a scalar back to CPU (such as `.item()` or a host-side bounds check).

**Different.** PyTorch avoids host readbacks on GPU index bounds checks by checking bounds inside the GPU kernel itself (using device-side assertions), and fuses optimizer steps (`foreach` / fused Adam) into far fewer GPU kernel launches than `WebGPUDevice`'s one-dispatch-per-primitive execution.
