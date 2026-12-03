Each workgroup owns one `Br = 16` block of query rows for one `(batch, head)` slice, with 16 threads so thread `tid` owns row `q_row = q_tile * 16 + tid`. How should thread `tid` cooperate with the other 15 threads to load a `16 x D` tile of `K` and `V` into `var<workgroup>` without breaking barrier uniformity on non-multiple sequence lengths?

---

Keep the outer K/V tile loop `for (var j = 0u; j < max_kv_tiles; j++)` outside any `if (q_row < S)` guard. At the top of each iteration, thread `tid` loads row `kv_row = j * 16u + tid` of `K` and `V` into `sK[tid * 64u + d]` and `sV[tid * 64u + d]` (writing `0.0` when `kv_row >= S`), then every thread executes `workgroupBarrier()`. Only the score computation and online update run inside `if (q_row < S)`, followed by a second uniform `workgroupBarrier()` at the bottom of the loop.

---

Inside `if (q_row < S)` for each K/V tile `j`, compute the masked tile scores and tile maximum `tile_max`, then rescale the running accumulators before adding the tile's weighted values:

```wgsl
let m_new = max(m_i, tile_max);
let alpha = select(0.0, exp(m_i - m_new), l_i > 0.0);
l_i = l_i * alpha;
for (var d: u32 = 0u; d < D; d = d + 1u) {
    o_acc[d] = o_acc[d] * alpha;
}
for (var c: u32 = 0u; c < 16u; c = c + 1u) {
    if (valid_mask[c] == 1u) {
        let p = exp(scores[c] - m_new);
        l_i = l_i + p;
        for (var d: u32 = 0u; d < D; d = d + 1u) {
            o_acc[d] = o_acc[d] + p * sV[c * 64u + d];
        }
    }
}
m_i = m_new;
```

After the `j` loop ends, divide `o_acc[d] / l_i` once per valid row `q_row < S` and write `Out`.
