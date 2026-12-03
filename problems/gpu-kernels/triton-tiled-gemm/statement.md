Implement a blocked matrix multiplication kernel in Triton (`swizzled_matmul_kernel`) with L2 cache program-ID swizzling, along with a PyTorch wrapper (`triton_matmul`). Each program computes one `BLOCK_M` by `BLOCK_N` output tile using `tl.dot`, stepping across the inner dimension `K` in slabs of `BLOCK_K` and ordering programs in vertical stripes of `GROUP_SIZE_M` row blocks to maximize L2 tile reuse.

## Background

In a naive 1-D launch grid ordered row by row (`pid_m = pid // num_pid_n`, `pid_n = pid % num_pid_n`), consecutive programs sweep across all `num_pid_n` column tiles of `B` while holding the same row tile of `A`. When `B` is larger than the GPU L2 cache, every tile of `B` is evicted before the next row of output tiles can reuse it.

Grouped (swizzled) ordering partitions the `num_pid_m` row tiles into horizontal groups of `GROUP_SIZE_M` row tiles. Within each group, programs advance down the `GROUP_SIZE_M` rows of a single column tile before moving to the next column tile. Programs running together share both `A` row tiles and `B` column tiles in L2.

## Specification

```python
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
): ...


def triton_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    block_m: int = 16,
    block_n: int = 16,
    block_k: int = 16,
    group_size_m: int = 4,
) -> torch.Tensor: ...
```

### `swizzled_matmul_kernel`

Launch `swizzled_matmul_kernel` on a 1-D grid of size `num_pid_m * num_pid_n`, where `M` is the number of rows of `A`, `K` is the shared inner dimension, `N` is the number of columns of `B`, `num_pid_m = ceil(M / BLOCK_M)`, and `num_pid_n = ceil(N / BLOCK_N)`. The pointers `a_ptr`, `b_ptr`, and `c_ptr` reference `float32` buffers for `A` of shape `(M, K)`, `B` of shape `(K, N)`, and `C` of shape `(M, N)`, indexed with element strides `(stride_am, stride_ak)`, `(stride_bk, stride_bn)`, and `(stride_cm, stride_cn)`.

Map linear program ID `pid = tl.program_id(0)` to tile coordinates `(pid_m, pid_n)` using Triton's grouped swizzle:

$$
\text{num\_pid\_in\_group} = \text{GROUP\_SIZE\_M} \cdot \text{num\_pid\_n}
$$

$$
\text{group\_id} = \lfloor \text{pid} / \text{num\_pid\_in\_group} \rfloor, \qquad \text{first\_pid\_m} = \text{group\_id} \cdot \text{GROUP\_SIZE\_M}
$$

$$
\text{group\_size\_m} = \min(\text{num\_pid\_m} - \text{first\_pid\_m},\; \text{GROUP\_SIZE\_M})
$$

$$
\text{pid\_m} = \text{first\_pid\_m} + \bigl((\text{pid} \bmod \text{num\_pid\_in\_group}) \bmod \text{group\_size\_m}\bigr)
$$

$$
\text{pid\_n} = \lfloor (\text{pid} \bmod \text{num\_pid\_in\_group}) / \text{group\_size\_m} \rfloor
$$

> [!WARNING]
> Do not simplify `pid_m` to `first_pid_m + (pid % group_size_m)`. In the final trailing group where `group_size_m < GROUP_SIZE_M`, `num_pid_in_group` is not always divisible by `group_size_m`, so omitting `% num_pid_in_group` shifts `pid_m` out of phase with `pid_n`.

Each program owns rows `offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)` and columns `offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)`. Initialize a `float32` accumulator `acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)`. Loop `k` from `0` to `K` in steps of `BLOCK_K`:

1. Form `offs_k = k + tl.arange(0, BLOCK_K)`.
2. Load a `(BLOCK_M, BLOCK_K)` tile of `A` with mask `(offs_m[:, None] < M) & (offs_k[None, :] < K)` and `other=0.0`.
3. Load a `(BLOCK_K, BLOCK_N)` tile of `B` with mask `(offs_k[:, None] < K) & (offs_n[None, :] < N)` and `other=0.0`.
4. Accumulate with `acc = tl.dot(a_tile, b_tile, acc)`.

After the loop, store `acc` into `C` with mask `(offs_m[:, None] < M) & (offs_n[None, :] < N)`.

### `triton_matmul`

`triton_matmul(a, b, *, block_m=16, block_n=16, block_k=16, group_size_m=4)` computes $C = A B$ by launching `swizzled_matmul_kernel` once.

- `a` and `b` may be non-contiguous strided views. Make contiguous copies if needed before launching the kernel. Do not modify `a` or `b` in place.
- Allocate a new output tensor `c` with shape `(M, N)`, dtype `a.dtype`, and device `a.device`.
- Launch `swizzled_matmul_kernel` on grid `(tl.cdiv(M, block_m) * tl.cdiv(N, block_n),)` passing the tensor strides and `BLOCK_M=block_m`, `BLOCK_N=block_n`, `BLOCK_K=block_k`, `GROUP_SIZE_M=group_size_m`.

## Shapes

| name | shape | dtype |
|---|---|---|
| `a` | `(M, K)` | `float32` |
| `b` | `(K, N)` | `float32` |
| return value `c` | `(M, N)` | `float32` |

## Toolkit

- `tl.program_id(0)` returns the 0-based index of the current program along grid axis 0.
- `tl.arange(0, BLOCK)` returns a 1-D `int32` block `[0, 1, ..., BLOCK - 1]`. Add an axis with `[:, None]` or `[None, :]` to build 2-D pointer grids.
- `tl.load(ptrs, mask=m, other=0.0)` reads elements where `m` is `True` and fills masked lanes with `0.0`.
- `tl.dot(a_tile, b_tile, acc)` computes `a_tile @ b_tile + acc` on 2-D blocks whose dimensions are powers of two and at least 16.
- `tl.store(ptrs, value, mask=m)` writes `value` where `m` is `True`.
- `tl.cdiv(x, y)` computes ceiling division `(x + y - 1) // y` both on the host and inside `@tl.jit` kernels.

## Example

Let `M = 18`, `K = 18`, `N = 20`, with `block_m = block_n = block_k = 16` and `group_size_m = 2`. Define `A` as `2.0` on the diagonal plus `A[0, 17] = 1.0`, and `B` as `1.0` in column `0` plus `B[r, r] = r + 1` on the diagonal (zeros elsewhere).

- The grid has `cdiv(18, 16) * cdiv(20, 16) = 4` programs ordered `(0, 0)`, `(1, 0)`, `(0, 1)`, `(1, 1)`, each running two `K` iterations (`k = 0` and `k = 16`).
- Selected outputs: `C[0, 0] = 3.0`, `C[0, 17] = 18.0`, `C[17, 0] = 2.0`, `C[17, 17] = 36.0`, and `C[17, 18] = 0.0`.

On a trailing group with `num_pid_m = 7`, `num_pid_n = 5`, `GROUP_SIZE_M = 4`, group 0 covers `pids 0..19` (`num_pid_in_group = 20`). In group 1 (`first_pid_m = 4`, `group_size_m = 3`), `pid = 20` maps to `pid_m = 4 + ((20 % 20) % 3) = 4`, `pid_n = 0`. Without `% num_pid_in_group`, `20 % 3 = 2` wrongly starts at `pid_m = 6`.

## Constraints

- $1 \le M, N, K \le 256$. `block_m`, `block_n`, and `block_k` are powers of two in $[16, 64]$. `group_size_m >= 1`.
- Tolerance against `float64` matmul rounded to `float32`: `rtol=1e-4`, `atol=1e-4`.
- **Cost limits:** On `M = 128`, `N = 128`, `K = 32`, `block = 16`, `group_size_m = 4`, a 16-tile LRU L2 cache (`tl.TileLoadTracker`) must reach at least `0.75` hit rate and at most `64` misses (row-major gets `0.4375` / `144` misses; grouped swizzling gets `0.8125` / `48` misses). Each program must call `tl.dot` once per `K` block.
- **Forbidden calls:** Do not call `torch.matmul`, `torch.mm`, `torch.bmm`, `torch.addmm`, `torch.einsum`, `torch.tensordot`, `torch.linalg.matmul`, or tensor `.matmul`/`.mm`/`.bmm` methods.
- **Portability:** Runs locally on CPU via `learnai.kit.tritonshim` (enforcing `tl.dot` power-of-two `>= 16` rules and bounds checks) and compiles through real Triton on CUDA tensors.

## Why this matters

Matrix multiplication dominates Transformer prefill and MLP compute. Modern Tensor Cores run fast enough that L2 bandwidth bottlenecks naive row-major scheduling. Triton's grouped PID swizzling lifts L2 hit rates from under 45% to over 80% with zero extra arithmetic, and the trailing-group modulo fix prevents misaligned tiles whenever `M` is not a multiple of `GROUP_SIZE_M * BLOCK_M`.
