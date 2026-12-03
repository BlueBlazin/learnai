If you compute `dX_c` inside chunk `c`, what denominator scales each valid token's logit gradient so that `d_hidden` and `d_weight` match `F.cross_entropy(..., reduction="mean")` over the entire sequence? Does that denominator depend on `chunk_size`, `N`, or the global count of non-ignored tokens `N_valid`?

---

First count `n_valid = int((targets != ignore_index).sum().item())` on the full `targets` tensor, and return zeros immediately if `n_valid == 0`. Then loop over sequence chunks `[start:end]` of size `C <= chunk_size`: compute `x_c = (h_c @ weight.T).contiguous()`, launch `cross_entropy_fwd_bwd_kernel[(C,)](...)` passing the global `n_valid`, and immediately compute `d_hidden[start:end] = x_c @ weight` and `d_weight += x_c.T @ h_c`. Inside the kernel, check `if target == ignore_index:` first to store `0.0` loss and zero the row of `logits_ptr` in place; otherwise run one loop over `range(0, n_cols, BLOCK_V)` for online `(m, d)` log-sum-exp, store `lse - x_target`, and run a second loop to overwrite `logits_ptr` in place with `tl.where(cols == target, probs - 1.0, probs) / n_valid`.

---

```python
m = float("-inf")
d = 0.0
for start in range(0, n_cols, BLOCK_V):
    cols = start + tl.arange(0, BLOCK_V)
    mask = cols < n_cols
    x = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
    tile_max = tl.max(x, axis=0)
    m_new = tl.maximum(m, tile_max)
    d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
    m = m_new

lse = m + tl.log(d)
x_target = tl.load(row_ptr + target).to(tl.float32)
tl.store(losses_ptr + row, lse - x_target)

inv_n = 1.0 / n_valid
for start in range(0, n_cols, BLOCK_V):
    cols = start + tl.arange(0, BLOCK_V)
    mask = cols < n_cols
    x = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
    probs = tl.exp(x - lse)
    grad = tl.where(cols == target, probs - 1.0, probs) * inv_n
    tl.store(row_ptr + cols, grad, mask=mask)
```

Remember to handle `if target == ignore_index:` at the top of the kernel by storing `0.0` to `losses_ptr + row`, zeroing every element of `row_ptr` in `BLOCK_V` tiles, and returning early.
