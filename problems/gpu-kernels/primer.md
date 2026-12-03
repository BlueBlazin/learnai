This module moves from GPU hardware primitives to the core compute kernels behind modern deep learning and LLM inference. Six standalone problems run live WebGPU compute shaders in WGSL (`learnai.kit.wgpukit`), and three standalone problems implement block-level Triton kernels (`learnai.kit.tritonshim`, runnable on CPU and portable to CUDA). Every kernel applies the same two principles: maximize data reuse in fast on-chip memory (shared memory and registers) and fuse memory-bound passes to cut global HBM traffic.

## 1. Shared-memory tiled GEMM

Multiplying `A` of shape `(M, K)` by `B` of shape `(K, N)` performs $2MNK$ floating-point operations. A naive kernel where each thread computes one output element `C[row, col]` reads $2K$ floats from global memory per output, giving an arithmetic intensity of only $0.25$ FLOP/byte.

Staging square $T \times T$ tiles of `A` and `B` into `var<workgroup>` shared memory lets all $T^2$ threads cooperatively load $2T^2$ floats once per $K$-tile and perform $2T^3$ FLOPs before advancing. Global memory traffic drops by a factor of $T$, lifting arithmetic intensity to $T / 4$ FLOP/byte (for `T = 16`, a 16x reduction in global reads). Arbitrary non-multiple matrix shapes require two rules:

1. **Zero-padded tile loads:** threads whose global indices fall outside `(M, K)` or `(K, N)` write `0.0` into shared memory so edge tiles contribute zero to the dot product.
2. **Two uniform `workgroupBarrier()` calls per `K`-tile:** one after loading `tileA` and `tileB` before the multiply-accumulate loop, and one after the loop so fast threads cannot overwrite the shared tiles before slow threads finish reading them. Both barriers must remain in uniform control flow outside any thread-dependent `if` branch.

## 2. 2-D register blocking and `vec4` vectorization

Even with `16x16` shared-memory tiling, each FMA still reads two floats from shared memory, leaving the kernel bottlenecked by shared-memory bandwidth and instruction issue. **2-D thread coarsening** assigns each thread in a `16x16` workgroup a $T_M \times T_N = 4 \times 4$ output sub-tile, covering a $B_M \times B_N = 64 \times 64$ output block per workgroup while stepping `K` in slabs of $B_K = 16$.

For each step `k` inside the shared slab, a thread loads 4 scalars from `tileA` and 4 scalars (one `vec4<f32>`) from `tileB` into registers, then executes a 4x4 outer product (`16` FMAs = `32` FLOPs) against its 16 register accumulators. Shared-memory reads per FMA drop by 4x (8 reads for 16 FMAs instead of 32), and global reads per output drop by another 4x. On 4-aligned shapes, binding `array<vec4<f32>>` issues 128-bit vectorized global loads and stores.

| GEMM level | output tile per WG | outputs per thread | global loads / FMA | shared loads / FMA |
|---|---:|---:|---:|---:|
| Naive | `16 x 16` | `1` | `2.00` | `0.00` |
| Shared tiled (`16x16`) | `16 x 16` | `1` | `0.125` | `2.00` |
| 2-D register blocked (`4x4` + `vec4`) | `64 x 64` | `16` | `0.031` | `0.50` |

## 3. Single-pass online softmax

Safe row-wise softmax subtracts the row maximum $m$ before exponentiating so large logits (such as `1e4`) never overflow float32 (`exp(89.0) = inf`). Standard safe softmax reads each row three times: once for the max, once for the sum of exponentials, and once to normalize.

**Online softmax** fuses the max and denominator passes into a single sweep using the associative state pair $(m, d)$, where $m$ is the running maximum and $d = \sum_j e^{x_j - m}$ is the running scaled denominator. Merging two partial summaries $(m_a, d_a)$ and $(m_b, d_b)$ rescales each denominator to the joint maximum:

$$m = \max(m_a, m_b), \qquad d = d_a \cdot e^{m_a - m} + d_b \cdot e^{m_b - m}.$$

In WGSL, one workgroup owns one row and handles arbitrary row lengths $N$ via a strided thread loop (`col = lid.x; col < N; col += 256`). Each thread accumulates its local $(m, d)$, then a single shared-memory tree reduction merges all 256 pairs into `(smax[0], ssum[0])`, and a final write pass emits `exp(x - row_max) / row_sum`. The entire operation runs in **one dispatch** with **zero intermediate global buffers**.

## 4. Fused RMSNorm + residual add

Transformer blocks add a sublayer output to the residual stream and immediately apply RMSNorm: $h = x + r$ and $y = \frac{h}{\sqrt{\frac{1}{D}\sum_j h_j^2 + \varepsilon}} \odot w$. Running the residual add and normalization as separate kernels writes $h$ to global memory and reads it right back. A fused single-dispatch kernel computes $h_j = x_j + r_j$ in registers, writes $h$ for the next block, reduces $\sum_j h_j^2$ in shared memory, and writes $y$ in the same launch. The fused backward kernel propagates `dy` through the RMS scaling term in one workgroup per row and accumulates per-workgroup partial weight gradients `dweight`.

## 5. FlashAttention-2 tiled online softmax

Materializing the $S \times S$ attention score matrix $S = Q K^T / \sqrt{d}$ consumes $O(S^2)$ HBM memory and bandwidth. FlashAttention-2 keeps a $B_r \times d$ query tile `Q_i` and unnormalized output accumulator `O_i` in registers, while streaming $B_c \times d$ blocks of `K_j` and `V_j` through on-chip shared memory:

1. Compute tile scores $S_{ij} = Q_i K_j^T / \sqrt{d}$ and apply any causal mask (`col > row -> -inf`).
2. Update running row max $m_{\text{new}} = \max(m_i, \text{rowmax}(S_{ij}))$ and rescale factor $\alpha = e^{m_i - m_{\text{new}}}$.
3. Accumulate $l_i \leftarrow \alpha \, l_i + \text{rowsum}(e^{S_{ij} - m_{\text{new}}})$ and $O_i \leftarrow \text{diag}(\alpha) O_i + e^{S_{ij} - m_{\text{new}}} V_j$.
4. **Deferred epilogue divide:** divide $O_i$ by $l_i$ once after all key/value blocks finish.

For causal attention, blocks strictly above the diagonal (`j_start > i_end`) are skipped completely, cutting both FLOPs and key/value memory reads in half.

## 6. 4-bit weight-only quantized GEMV

Single-token LLM decoding (`batch = 1`) turns matrix multiplication into memory-bound matrix-vector multiplication (`y = x @ W^T`). Packing 8 unsigned 4-bit integers (`0..15`) into one `u32` shrinks weight bandwidth by nearly 8x relative to FP32. A fused quantized GEMV kernel loads packed `u32` words directly into registers, extracts each 4-bit nibble with `(word >> (4u * shift)) & 0xFu`, dequantizes on the fly using its per-group scale and zero point, accumulates `x * w` across `K` in registers, and finishes with a shared-memory tree reduction per output row. No dequantized float weight matrix is ever allocated in global memory.

## 7. Block-level ML kernels in Triton

Triton programs operate on 2-D tiles (`tl.load`, `tl.dot`, `tl.store`) instead of individual scalar threads, letting the compiler manage shared-memory staging and Tensor Core lowering. Three production Triton patterns complete this track:

- **L2-swizzled blocked GEMM (`tl.dot` + `GROUP_SIZE_M`):** `tl.dot` requires power-of-two tile dimensions `>= 16` and accumulates in FP32. Grouping workgroups into vertical stripes of `GROUP_SIZE_M` row tiles maximizes L2 cache reuse of both `A` and `B`. In the trailing group where `group_size_m < GROUP_SIZE_M`, `pid_m` must use `(pid % num_pid_in_group) % group_size_m` so row and column indices stay aligned.
- **Chunked linear cross-entropy:** Computing `lm_head` logits and cross-entropy over sequence chunks of size `C` reduces peak activation memory from $O(N \cdot V)$ to $O(C \cdot V)$. Online log-sum-exp computes per-token losses and overwrites chunk logits in place with `(exp(x - lse) - I(v == y)) / N_valid` before running chunked backward matmuls.
- **FlashAttention-2 with causal tile skipping:** Splitting the key/value loop into full lower-triangular tiles (zero masking) and diagonal boundary tiles (explicit `col <= row` mask) skips all upper-triangular tiles without loading them from HBM.

## 8. The problems

| order | problem | framework / hardware | what you build |
|---|---|---|---|
| 10 | `kernel-tiled-gemm` | Python / WebGPU | `16x16` shared-memory tiled GEMM in WGSL with non-multiple bounds |
| 20 | `kernel-register-gemm` | Python / WebGPU | `64x64x16` 2-D `4x4` register-blocked and `vec4`-vectorized GEMM in WGSL |
| 30 | `kernel-fused-softmax` | Python / WebGPU | single-dispatch online row-softmax in WGSL with zero scratch buffers |
| 40 | `kernel-fused-rmsnorm-residual` | Python / WebGPU | fused RMSNorm + residual add forward and backward in WGSL |
| 50 | `kernel-flash-attention` | Python / WebGPU | tiled causal and non-causal FlashAttention-2 forward in WGSL |
| 60 | `kernel-quantized-gemv` | Python / WebGPU | 4-bit groupwise packed weight-only quantized GEMV in WGSL |
| 70 | `triton-tiled-gemm` | PyTorch / CPU (Triton) | `tl.dot` blocked GEMM with `GROUP_SIZE_M` L2 PID swizzling |
| 80 | `triton-fused-cross-entropy` | PyTorch / CPU (Triton) | chunked linear cross-entropy with online LSE and in-place backward |
| 90 | `triton-flash-attention` | PyTorch / CPU (Triton) | Triton FlashAttention-2 with strict causal tile skipping |
