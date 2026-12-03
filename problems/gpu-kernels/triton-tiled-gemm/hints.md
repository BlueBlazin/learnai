Think about what happens to a 16-tile LRU L2 cache when `M = N = 128`, `K = 32`, and `BLOCK_M = BLOCK_N = BLOCK_K = 16`. Each `pid_n` needs 2 tiles of `B` (one per `K` block), and there are 8 column tiles (`16` tiles of `B` across a full row). If programs sweep across all 8 columns of row 0 before starting row 1, how many `B` tiles are still in the cache when row 1 returns to column 0? How does grouping 4 rows per column change reuse of both `A` and `B`?

---

Implement the swizzle mapping first inside `swizzled_matmul_kernel`: compute `num_pid_m`, `num_pid_n`, `num_pid_in_group = GROUP_SIZE_M * num_pid_n`, `group_id = pid // num_pid_in_group`, `first_pid_m = group_id * GROUP_SIZE_M`, and `group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)`. Then compute `pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)` and `pid_n = (pid % num_pid_in_group) // group_size_m`. Build 2-D pointer grids using `offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak` and `offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn`, mask both axes on every `tl.load` with `other=0.0`, accumulate with `acc = tl.dot(a_tile, b_tile, acc)`, and store with `(offs_m[:, None] < M) & (offs_n[None, :] < N)`.

---

```python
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
    a_tile = tl.load(
        a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
        mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
        other=0.0,
    )
    b_tile = tl.load(
        b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
        mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
        other=0.0,
    )
    acc = tl.dot(a_tile, b_tile, acc)
```

Finish by storing `acc` into `c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn` with `mask=(offs_m[:, None] < M) & (offs_n[None, :] < N)`. In `triton_matmul`, call `.contiguous()` on both `a` and `b` before launching on grid `(tl.cdiv(M, block_m) * tl.cdiv(N, block_n),)`.
