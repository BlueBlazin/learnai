A query tile `pid_m` covers rows `start_m` through `min(start_m + BLOCK_M, seq_len) - 1`. In causal attention (`col <= row`), what is the largest key index any valid query in this block can attend to? How should you set the upper bound of `for start_n in range(0, hi, BLOCK_N):` so strictly upper-triangular `K` and `V` tiles are never loaded?

---

Launch `flash_attn_fwd_kernel` on a 2-D grid `(tl.cdiv(seq_len, block_m), B * H)`. Inside the kernel, offset all four base pointers by `pid_bh * stride_bh`, load `q` once with mask `offs_m[:, None] < seq_len` and `other=0.0`, and initialize `m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)`, `l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)`, and `acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)`. Set `hi = min(start_m + BLOCK_M, seq_len) if CAUSAL else seq_len`. In each loop step, load `k` and `v` masked by `offs_n[:, None] < seq_len`, compute `scores = tl.dot(q, tl.trans(k)) * scale`, mask invalid keys (both `offs_n >= seq_len` and, when `CAUSAL`, `offs_n > offs_m`) to `float("-inf")`, compute `m_new = tl.maximum(m_i, tl.max(scores, axis=1))`, rescale `l_i` and `acc` by `alpha = tl.exp(m_i - m_new)`, add `tl.sum(p, axis=1)` and `tl.dot(p, v, acc)`, and divide `acc / l_i[:, None]` once after the loop.

---

```python
hi = min(start_m + BLOCK_M, seq_len) if CAUSAL else seq_len
for start_n in range(0, hi, BLOCK_N):
    offs_n = start_n + tl.arange(0, BLOCK_N)
    kv_mask = offs_n[:, None] < seq_len
    k = tl.load(k_base + offs_n[:, None] * stride_s + offs_d[None, :] * stride_d, mask=kv_mask, other=0.0)
    v = tl.load(v_base + offs_n[:, None] * stride_s + offs_d[None, :] * stride_d, mask=kv_mask, other=0.0)

    scores = tl.dot(q, tl.trans(k)) * scale
    valid = offs_n[None, :] < seq_len
    if CAUSAL:
        valid = valid & (offs_n[None, :] <= offs_m[:, None])
    scores = tl.where(valid, scores, float("-inf"))

    m_ij = tl.max(scores, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(scores - m_new[:, None])
    l_i = alpha * l_i + tl.sum(p, axis=1)
    acc = tl.dot(p, v, acc * alpha[:, None])
    m_i = m_new

tl.store(o_base + offs_m[:, None] * stride_s + offs_d[None, :] * stride_d, acc / l_i[:, None], mask=offs_m[:, None] < seq_len)
```

Notice why `offs_n[None, :] < seq_len` is required on `scores` even though `k` was loaded with `other=0.0`: a zero-padded key produces score `0.0`, which yields `exp(0.0) = 1.0` instead of `0.0` unless masked to `float("-inf")`.
