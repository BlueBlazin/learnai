After this final milestone your `"webgpu"` backend implements the entire `dyad` device contract (`take`, `put`, and race-free atomic `put_add` in WGSL), supports every indexing and scatter operation on the GPU, and runs unmodified `nabla` neural network training (`RNNLanguageModel`, `Adam`, `train_truncated_bptt`, and gated cells) directly on `"webgpu"` with zero changes to `dyad` or `nabla`.

## What is already in your file

Your file already holds `NumpyDevice`, `FastNumpyDevice`, and `WebGPUDevice` with memory, `_pack_strided_meta`, `_get_pipeline`, `_dispatch`, `binary`, `fill`, `copy`, `unary`, `where`, `reduce`, and `matmul`, along with `_WGPU_TYPE`, `_WORKGROUP_SIZE = 64`, and imports `array`, `math`, `struct`, `numpy as np`, `wgpu`, and `dyad as dd`. Both `dyad` and `nabla` are provided libraries in this lesson: add `import random` and `import nabla as nb` in your file to use them in `train_rnn_on_device`.

Search for `# ---- backend-webgpu-training ----`: your seven stubs sit in three places (three shader builders `_wgsl_take_source`, `_wgsl_put_source`, `_wgsl_put_add_source`, three `WebGPUDevice` methods `take`, `put`, `put_add`, and the top-level training entry point `train_rnn_on_device`).

## Mental model

### Flat-position gather, scatter, and atomic accumulation

`dyad` builds `gather`, `index_select`, `scatter_`, `scatter_add_`, `index_put_`, `index_add_`, tensor indexing, and boolean mask indexing out of ordinary tensor arithmetic plus three flat-position kernels:

1. **`take(dst, src_buffer, positions)`** gathers from flat storage: each thread `i` decodes its strided offsets `pd` (in `dst`) and `pp` (in `positions`, stored as `i32` on the GPU) and executes `O[pd] = S[u32(P[pp])]`. Every thread writes a distinct cell of `dst`, so there are no write races.
2. **`put(dst_buffer, positions, src)`** scatters into flat storage: each thread `i` decodes `pp` and `ps` and writes `O[u32(P[pp])] = S[ps]`. When `positions` contains duplicate indices, `dyad`'s `put` contract (matching PyTorch) guarantees only that the cell holds one of the written values, with no required thread ordering.
3. **`put_add(dst_buffer, positions, src)`** accumulates into flat storage: repeated target indices are guaranteed during training, because every backward pass through `nabla.Embedding` accumulates gradients for every occurrence of the same token ID into the same row of the embedding table. Plain `O[dst_idx] = O[dst_idx] + val` loses updates whenever two GPU threads read the same old value simultaneously.

WGSL provides hardware atomics only on 32-bit integers (`atomic<i32>` and `atomic<u32>`):
- For `dd.int64` (`i32` on GPU), declare `O` as `array<atomic<i32>>` and update with `atomicAdd(&O[dst_idx], val)`.
- For `dd.bool` (`u32` `0u`/`1u` on GPU), `put_add` is logical OR, so declare `O` as `array<atomic<u32>>` and update with `atomicOr(&O[dst_idx], val)`.
- For `dd.float32`, WGSL has **no `atomic<f32>`**. Because `f32` and `u32` share the same 32-bit storage layout, declare `O` as `array<atomic<u32>>` and use a compare-and-swap (CAS) loop: read `old_bits = atomicLoad(&O[dst_idx])`, reinterpret as `f32`, add `val`, reinterpret back to `u32` (`new_bits`), and attempt `atomicCompareExchangeWeak(&O[dst_idx], old_bits, new_bits)`, repeating until `res.exchanged` is true.

![Because WGSL lacks atomic float32, put_add views the target buffer as atomic u32 and retries atomicCompareExchangeWeak with bitcast float32 addition until exchanged.](assets/gpu-f32-cas-loop.svg)

### Where CPU readbacks happen during GPU training

Even when every tensor operation runs in WGSL shaders, `dev.readbacks` is not zero during indexing or training. Two places force host synchronization by design:
- `dyad`'s tensor indexing bounds check (`table[tok]`) computes the minimum and maximum of each index tensor and calls `.item()` on both (`2` readbacks per index tensor).
- `nabla.train_truncated_bptt` logs `loss.item()` each step and `clip_grad_norm_` reads each parameter gradient's squared L2 norm scalar via `.item()`.

Every parameter, activation, gradient, and Adam state buffer stays resident on the GPU throughout training.

> [!CHECK Suppose 1,024 GPU threads call `put_add` with `val = 0.25` targeting only 4 indices (`i % 4`) of a zero-initialized `float32` buffer. What should each of the 4 slots hold afterward, and why does a non-atomic `O[idx] += val` fail while the CAS loop succeeds?]
> Each slot receives `256` contributions of `0.25` and must equal `64.0`. Non-atomic `O[idx] = O[idx] + val` lets parallel threads in the same workgroup load the same stale `O[idx]` and overwrite one another's additions, leaving a value far below `64.0`. In the CAS loop, only one colliding thread wins `atomicCompareExchangeWeak`; every other thread sees `res.exchanged == false`, reloads the updated bits, and retries until all 256 additions land.

## Specification

Implement `_wgsl_take_source`, `_wgsl_put_source`, `_wgsl_put_add_source`, `WebGPUDevice.take`, `WebGPUDevice.put`, `WebGPUDevice.put_add`, and `train_rnn_on_device`.

### `_wgsl_take_source(dtype)` and `WebGPUDevice.take(self, dst, src_buffer, positions)`

- `_wgsl_take_source(dtype)` builds a strided WGSL compute shader with `Meta` matching `_pack_strided_meta(dst.shape, (dst, positions))`, `@group(0)` bindings `0: S (read array<t>)`, `1: P (read array<i32>)`, `2: O (read_write array<t>)`, `3: M (read Meta)`, `@workgroup_size(64)`, 2-D thread index `i`, right-to-left odometer decoding `pd` and `pp`, and `O[pd] = S[u32(P[pp])]`.
- `WebGPUDevice.take` returns immediately if `0 in dst.shape`, otherwise computes `count`, caches its pipeline under `("take", dtype.name)` via `_get_pipeline`, packs metadata with `_pack_strided_meta(dst.shape, (dst, positions))`, and calls `_dispatch(pipe, (src_buffer, positions.buffer), dst.buffer, meta, count)`.

### `_wgsl_put_source(dtype)` and `WebGPUDevice.put(self, dst_buffer, positions, src)`

- `_wgsl_put_source(dtype)` builds a strided WGSL compute shader with `Meta` matching `_pack_strided_meta(positions.shape, (positions, src))`, `@group(0)` bindings `0: P (read array<i32>)`, `1: S (read array<t>)`, `2: O (read_write array<t>)`, `3: M (read Meta)`, decoding `pp` and `ps`, and writing `O[u32(P[pp])] = S[ps]`.
- `WebGPUDevice.put` returns immediately if `0 in positions.shape`, otherwise caches its pipeline under `("put", dtype.name)` via `_get_pipeline`, packs metadata with `_pack_strided_meta(positions.shape, (positions, src))`, and calls `_dispatch(pipe, (positions.buffer, src.buffer), dst_buffer, meta, count)`.

### `_wgsl_put_add_source(dtype)` and `WebGPUDevice.put_add(self, dst_buffer, positions, src)`

- `_wgsl_put_add_source(dtype)` uses the same `Meta` and bindings `0: P (read array<i32>)`, `1: S (read array<src_t>)`, `2: O (read_write atomic array)`, `3: M (read Meta)`, performing:
  - `atomicAdd(&O[dst_idx], val)` on `array<atomic<i32>>` for `dd.int64`
  - `atomicOr(&O[dst_idx], val)` on `array<atomic<u32>>` for `dd.bool`
  - an `atomicCompareExchangeWeak` CAS loop with `bitcast<f32>` and `bitcast<u32>` on `array<atomic<u32>>` for `dd.float32`
- `WebGPUDevice.put_add` returns immediately if `0 in positions.shape`, otherwise caches its pipeline under `("put_add", dtype.name)` via `_get_pipeline`, packs metadata with `_pack_strided_meta(positions.shape, (positions, src))`, and calls `_dispatch(pipe, (positions.buffer, src.buffer), dst_buffer, meta, count)`.

### `train_rnn_on_device(sequence, vocab_size, embed_dim=8, hidden_dim=16, *, steps=25, lr=0.08, max_grad_norm=5.0, seed=0, device="webgpu")`

- Resolve `dev = dd.device(device)` and initialize `rng = random.Random(seed)`.
- Build `model = nb.RNNLanguageModel(vocab_size, embed_dim, hidden_dim, generator=rng, dtype=dd.float32, device=dev)` and `opt = nb.Adam(model.parameters(), lr=lr)`.
- Create `tokens = dd.tensor([sequence[:-1]], dtype=dd.int64, device=dev)` and `targets = dd.tensor([sequence[1:]], dtype=dd.int64, device=dev)`, form `chunks = [(tokens, targets)] * steps`, and run `losses, _ = nb.train_truncated_bptt(model, chunks, opt, max_grad_norm=max_grad_norm, dtype=dd.float32, device=dev)`.
- Return `(model, losses)` where every model parameter resides on `dev` in `float32` and `losses` is the list of `steps` pre-update Python float losses.

### Verification summary

| what is verified | how the suite checks it |
|---|---|
| `take`, `put`, and atomic `put_add` | Direct calls, strided/offset views, 0-D, empty, same-buffer aliasing, and high-contention `put_add` (1,024 threads into 4 slots) across `float32`, `int64`, and `bool` |
| Full `dyad` indexing on `"webgpu"` | `index_select`, `gather`, `scatter_`, `scatter_add_`, `index_put_`, `index_add_`, multi-index broadcast `x[i, j]`, `x[mask]`, and `nonzero` vs PyTorch 2.15 |
| Readback and pipeline telemetry | `table[tok]` triggers `2` bounds-check readbacks; `_get_pipeline` caches all three kernels; GPU training records `dispatches > 100` and `readbacks > 0` |
| Unmodified `nabla` training on GPU | `train_rnn_on_device` matches `"numpy"` step for step (`< 1e-4`) with sharp loss drop, all params on `"webgpu"`, plus unmodified `nabla.train_gated_lm("gru", ...)` on `"webgpu"` |

## Example

1. **Accumulating scatter (`put_add`):** Starting from `[0.0, 0.0, 0.0, 0.0]`, calling `index_put_((idx,), vals, accumulate=True)` with `idx = [0, 2, 0, 2, 0]` and `vals = [1.5, 2.0, 0.5, 3.0, 4.0]` on `"webgpu"` yields `[6.0, 0.0, 5.0, 0.0]`.
2. **Indexing readback telemetry:** Indexing an `(8, 4)` WebGPU table with `tok = [1, 3, 5]` (`table[tok]`) performs `2` CPU readbacks (for `dyad`'s `min`/`max` bounds check on `tok`) and `9` GPU compute dispatches.
3. **Training on `"webgpu"` vs `"numpy"`:** Running `train_rnn_on_device([0, 1, 2, 3, 1, 2, 0, 3], vocab_size=4, embed_dim=6, hidden_dim=8, steps=8, lr=0.08, seed=0, device=dev)` produces step 0 loss `1.4923`, step 1 loss `1.1812`, and step 7 loss `0.3288` on both `"numpy"` and `"webgpu"`, with maximum step-for-step difference `< 1e-6`.

## Constraints

- `take`, `put`, and `put_add` must cache pipelines via `self._get_pipeline` and handle aliasing via `self._dispatch`.
- `put_add` must be race-free under high thread contention across `float32`, `int64`, and `bool`.
- `train_rnn_on_device` must run unmodified `nabla` directly on `dd.device(device)` without silently substituting `"numpy"` or `"python"`.
- No PyTorch, JAX, MLX, or TensorFlow in your file.

## Why this matters

This milestone completes the architecture of a real deep learning stack built from scratch: a tensor front end (`dyad`), a reverse-mode autograd engine (`nabla`), and a GPU compute backend (`WebGPUDevice`) separated cleanly by a small device contract. Changing `device="numpy"` to `device="webgpu"` moves an entire RNN or GRU training loop onto GPU shaders with zero changes to the model, optimizer, or autograd engine.
