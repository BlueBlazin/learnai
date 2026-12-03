## The idea

Blocked matrix multiplication assigns each Triton program one `(BLOCK_M, BLOCK_N)` output tile of `C` and steps across the shared `K` dimension in slabs of `BLOCK_K`. Within each slab, `tl.dot(a_tile, b_tile, acc)` multiplies a `(BLOCK_M, BLOCK_K)` tile by a `(BLOCK_K, BLOCK_N)` tile and adds the result into a `float32` register accumulator. Because `tl.dot` lowers directly to GPU Tensor Core matrix instructions, Triton requires all three tile dimensions (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`) to be powers of two and at least 16.

**Why row-major PIDs thrash L2.** With row-major scheduling (`pid_m = pid // num_pid_n`, `pid_n = pid % num_pid_n`), consecutive programs share one row tile of `A` while sweeping across every column tile of `B`. On a `128 x 128 x 32` GEMM with `16 x 16 x 16` tiles, one full row visits 8 column tiles of `B`, touching `16` distinct `B` tiles and `2` `A` tiles (`18` tiles total). In a 16-tile LRU cache, every `B` tile is evicted before row 1 starts back at column 0, leaving a 0% L2 hit rate on `B` and `43.75%` overall (`144` misses out of `256` loads).

**Super-grouped L2 swizzling.** Grouping `GROUP_SIZE_M = 4` consecutive row tiles traverses columns vertically: `(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), ...`. All four programs in column 0 reuse the same `2` `B` tiles (`75%` hit rate on `B`), while keeping only `8` `A` tiles plus `2` `B` tiles (`10 <= 16`) live in L2 as the group moves to column 1. Every `A` tile is loaded once per group and reused across all 8 columns, lifting total L2 hit rate to `81.25%` (`48` misses out of `256` loads).

**Trailing-group clamping and alignment.** When `num_pid_m` is not divisible by `GROUP_SIZE_M`, the final group has only `group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)` rows. Inside that group, the local index is `local_pid = pid % num_pid_in_group`. Reducing `pid` modulo `num_pid_in_group` before taking `% group_size_m` ensures `local_pid = 0` always maps to `(first_pid_m, 0)`. Both `tl.cdiv(M, BLOCK_M)` and `(M + BLOCK_M - 1) // BLOCK_M` work identically inside `@tl.jit` kernels and on the host.

## Reference solution (PyTorch)

```python
import torch

from learnai.kit import tritonshim as tl


@tl.jit
def swizzled_matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = (M + BLOCK_M - 1) // BLOCK_M
    num_pid_n = (N + BLOCK_N - 1) // BLOCK_N
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_tile = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b_tile = tl.load(b_ptrs, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a_tile, b_tile, acc)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
    group_size_m: int = 4,
) -> torch.Tensor:
    a_c = a.contiguous()
    b_c = b.contiguous()
    m, k = a_c.shape
    _, n = b_c.shape
    c = torch.empty((m, n), dtype=a_c.dtype, device=a_c.device)
    grid = (tl.cdiv(m, block_m) * tl.cdiv(n, block_n),)
    swizzled_matmul_kernel[grid](
        a_c,
        b_c,
        c,
        m,
        n,
        k,
        a_c.stride(0),
        a_c.stride(1),
        b_c.stride(0),
        b_c.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_SIZE_M=group_size_m,
    )
    return c
```

## Common mistakes

- **Row-major PID mapping (`row_major_pids`).** Ignoring `GROUP_SIZE_M` produces the exact numeric output, but evicts `B` tiles from L2 before reuse and fails the L2 hit-rate bound.
- **Unclamped trailing group (`no_group_clamp`).** Using `GROUP_SIZE_M` instead of `min(num_pid_m - first_pid_m, GROUP_SIZE_M)` assigns out-of-range `pid_m` values in the final group and leaves the rightmost output tiles uncomputed.
- **Missing inner modulo (`missing_inner_mod`).** Writing `first_pid_m + (pid % group_size_m)` shifts the trailing group's row index whenever `num_pid_in_group` is not a multiple of `group_size_m`.
- **Missing `K` mask (`no_k_mask`).** Masking only `M` and `N` causes out-of-bounds loads on the final `K` slab whenever `K` is not divisible by `BLOCK_K`.
- **Omitting `other=0.0` (`missing_other_zero`).** Masked-off lanes are undefined on GPUs (and `NaN` in `tritonshim`), which contaminates the `tl.dot` product on every partial tile.
- **Calling PyTorch matmul built-ins (`uses_builtin`).** Bypassing the Triton kernel violates the problem rules and is caught by the `forbidden` guard and kernel launch checks.

## Complexity

Total floating-point work is $2MNK$ FLOPs across $\lceil M / B_M \rceil \cdot \lceil N / B_N \rceil$ programs, each performing $\lceil K / B_K \rceil$ calls to `tl.dot`. Within a swizzled group of $G$ row tiles by $N_t$ column tiles, L2 misses drop from $O(G \cdot N_t \cdot K_t)$ to $O((G + N_t) \cdot K_t)$, reducing HBM traffic by roughly $G \times$ when a group's `A` strip fits in L2.

## In the wild

This exact PID swizzling pattern comes from Triton's official `03-matrix-multiplication.py` tutorial and is used across production Triton GEMM templates in TorchInductor, vLLM, and CUTLASS threadblock swizzling (`GemmIdentityThreadblockSwizzle`). On CPU, `learnai.kit.tritonshim` validates the exact kernel logic and L2 tile reuse; on a CUDA GPU with Triton installed, `tl.launch` hands the unchanged kernel source to the real Triton compiler.
