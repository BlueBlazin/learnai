Implement 4-bit weight packing (`pack_int4_weights`) and a single-dispatch WGSL 4-bit weight-only quantized matrix-vector multiplication kernel (`quantized_gemv_wgsl`). Unpacking 4-bit nibbles in registers and dequantizing on the fly avoids allocating a float32 weight matrix in global memory and cuts decode weight bandwidth by nearly 8x.

## Specification

```python
import numpy as np
from learnai.kit.wgpukit import WGPUContext

def pack_int4_weights(w_q: np.ndarray) -> np.ndarray: ...

def quantized_gemv_wgsl(
    x: np.ndarray,
    w_packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    group_size: int = 64,
    *,
    ctx: WGPUContext | None = None,
) -> np.ndarray: ...
```

### 1. `pack_int4_weights(w_q)`

Pack a 2-D integer array `w_q` of shape `(N, K)` containing unsigned 4-bit codes in `[0, 15]` (with `K % 8 == 0`) into a C-contiguous `uint32` array of shape `(N, K // 8)`. Each `uint32` word holds 8 consecutive codes in little-endian nibble order, placing nibble `i` (`0 <= i < 8`) at bits `[4*i .. 4*i + 3]`:

$$\text{packed}[n, w] = \sum_{i=0}^{7} \text{w\_q}[n, 8w + i] \cdot 16^i = \big|_{i=0}^{7} \left(\text{uint32}(\text{w\_q}[n, 8w + i]) \ll 4i\right).$$

Validation: raise `ValueError` if `w_q` is not 2-D, does not have an integer dtype, has `K % 8 != 0`, or contains any code outside `[0, 15]`. For `N == 0` or `K == 0`, return an empty `uint32` array of shape `(N, K // 8)`.

### 2. `quantized_gemv_wgsl(x, w_packed, scales, biases, group_size=64, *, ctx=None)`

Compute the quantized matrix-vector product $y = x \, W_{\text{dequant}}^T$ on GPU, where `x` is a 1-D float32 input vector of length `K`, `w_packed` is a 2-D `uint32` packed weight matrix of shape `(N, K // 8)`, `scales` and `biases` are 2-D float32 per-group quantization parameters of shape `(N, K // group_size)`, and `group_size` ($G$) is a positive multiple of `8`.

For each output row $n \in [0, N)$ and column $k \in [0, K)$, let word index $w = \lfloor k / 8 \rfloor$, nibble offset $i = k \bmod 8$, and group index $g = \lfloor k / G \rfloor$:

$$c_{n, k} = \left(\text{w\_packed}[n, w] \gg (4 i)\right) \mathbin{\&} \text{0xF}, \qquad W_{\text{dequant}}[n, k] = c_{n, k} \cdot \text{scales}[n, g] + \text{biases}[n, g], \qquad y_n = \sum_{k=0}^{K-1} x_k \cdot W_{\text{dequant}}[n, k].$$

Return a C-contiguous 1-D float32 array `y` of shape `(N,)` computed in **one WGSL compute dispatch**:

- Launch one multi-thread workgroup per output row (`workgroups = (N, 1, 1)`, such as `@workgroup_size(256, 1, 1)`).
- Each thread loops over packed `u32` words with stride `WORKGROUP_SIZE` (`w_idx = tid; w_idx < K / 8; w_idx += 256u`), unpacks all 8 nibbles in registers, dequantizes with the group's `(scale, bias)`, and accumulates `x[k] * w_val`.
- Reduce the per-thread partial dot products along `K` in `var<workgroup>` shared memory using uniform `workgroupBarrier()` calls, and write `y[n]` from thread `0`.
- Never allocate a dequantized float32 weight buffer on GPU (`buffers_allocated <= 5` for `x`, `w_packed`, `scales`, `biases`, and `y`).

Validation and edge behavior:

- Raise `ValueError` if `x` is not 1-D, `w_packed` is not 2-D `uint32`, `group_size <= 0` or `group_size % 8 != 0`, `K % 8 != 0`, `w_packed.shape[1] * 8 != K`, `K % group_size != 0`, or `scales`/`biases` do not have shape `(N, K // group_size)`.
- If `N == 0`, return an empty float32 array of shape `(0,)` with zero dispatches. If `K == 0`, return a zero float32 array of shape `(N,)` with zero dispatches.

## Mental model

During single-token LLM decoding (`batch = 1`), linear projections are strictly memory-bandwidth bound because each weight is read once and multiplied by a single activation scalar. Packing 8 4-bit weights into one `u32` shrinks weight storage by 8x relative to FP32, plus a small per-group metadata overhead (`2` floats per `group_size` weights).

| approach (`N=256, K=2048, G=64`) | GPU dispatches | storage buffers | peak GPU memory |
|---|---:|---:|---:|
| Dequantize to FP32 buffer + GEMV | `2` | `6` | `2.43 MiB` |
| Fused in-register 4-bit GEMV | `1` | `5` | `0.33 MiB` |

> [!TIP]
> Because `group_size` is a multiple of `8`, all 8 nibbles inside a single `u32` word belong to the exact same quantization group `g = (w_idx * 8u) / params.group_size`. Load `scales[row * num_groups + g]` and `biases[row * num_groups + g]` once per word instead of 8 times.

> [!CHECK What happens if a 4-bit code of `10` (`0xA`) sits in nibble `i = 7` of a word?]
> Shifting `10` left by 28 bits sets bit 31 (`0xA0000000`). Keeping both `pack_int4_weights` and WGSL shifts strictly unsigned (`np.uint32` and `u32`) avoids sign-extension corruption on codes `8..15`.

## Toolkit

- `gpu_ctx = ctx if ctx is not None else get_context()` selects the active `WGPUContext`.
- `WGPUContext.upload` and `run_kernel` accept `np.uint32` arrays directly, binding them to `var<storage, read> w_packed: array<u32>;` in WGSL.
- `pack_u32(N, K, group_size, num_groups)` packs a 16-byte uniform struct matching `struct Params { N: u32, K: u32, group_size: u32, num_groups: u32 };`.
- Extract nibble `shift` (`0u..7u`) in WGSL with `let code = f32((word >> (4u * shift)) & 0xFu);`.

## Example

```python
import numpy as np

w_q = np.array([
    [3, 14, 0, 9, 5, 12, 1, 6, 15, 2, 8, 4, 11, 7, 13, 10],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
], dtype=np.uint8)
w_packed = pack_int4_weights(w_q)
# array([[0x61C590E3, 0xAD7B482F],
#        [0x76543210, 0xFEDCBA98]], dtype=uint32)

scales = np.array([[0.25, 0.5], [0.1, 0.2]], dtype=np.float32)
biases = np.array([[-1.0, -2.0], [-0.5, -1.5]], dtype=np.float32)
x = np.arange(1, 17, dtype=np.float32) * np.float32(0.25)

quantized_gemv_wgsl(x, w_packed, scales, biases, group_size=8)
# array([65.5625  , 21.800001], dtype=float32)
```

## Constraints

- `pack_int4_weights` is checked exactly on CPU (including unsigned bit-31 codes and input validation).
- `quantized_gemv_wgsl` must match float32 dequantized `W_dequant @ x` within `rtol = 1e-4` and `atol = 5e-4` across group sizes `8, 16, 32, 64, 128` and widths up to `K = 4096`.
- Every non-empty GPU call must use **exactly 1 dispatch**, **1 readback**, **at most 5 storage buffers**, `peak_bytes <= x.nbytes + w_packed.nbytes + scales.nbytes + biases.nbytes + N * 4` (strictly below `N * K * 4` on `256 x 2048`), `var<workgroup>`, `workgroupBarrier()`, and workgroup size `> 1`.

## Why this matters

Weight-only 4-bit quantization (AWQ, GPTQ, MLX 4-bit, llama.cpp Q4) unlocks local LLM inference by shrinking model memory by nearly 8x over FP32 and 4x over FP16. Those savings only translate into decode tokens-per-second when the GEMV kernel unpacks and dequantizes weights directly inside GPU registers rather than materializing dequantized float weights in HBM.
