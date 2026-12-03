In `pack_int4_weights`, reshape `(N, K)` into `(N, K // 8, 8)` as `np.uint32` so nibble `i` shifts left by `4 * i`. In the WGSL kernel, why should each thread loop over packed `u32` words (`w_idx`) rather than individual columns `k`?

---

Looping over packed `u32` words (`for (var w_idx = tid; w_idx < K / 8u; w_idx += 256u)`) ensures each `u32` word is read from global memory only once and that adjacent threads read adjacent 32-bit words (100% coalesced). Inside the word loop, compute `k_base = w_idx * 8u` and `g = k_base / params.group_size`, load `sc` and `bi` once, then loop `shift = 0u..7u` to unpack each nibble in registers.

---

The inner word-unpacking loop and shared-memory reduction are:

```wgsl
var acc: f32 = 0.0;
for (var w_idx: u32 = tid; w_idx < num_words; w_idx = w_idx + 256u) {
    let word = w_packed[row * num_words + w_idx];
    let k_base = w_idx * 8u;
    let g = k_base / params.group_size;
    let sc = scales[row * params.num_groups + g];
    let bi = biases[row * params.num_groups + g];
    for (var shift: u32 = 0u; shift < 8u; shift = shift + 1u) {
        let code = f32((word >> (4u * shift)) & 0xFu);
        acc = acc + x_in[k_base + shift] * (code * sc + bi);
    }
}
ssum[tid] = acc;
workgroupBarrier();
// Reduce ssum[0..255] with stride s = 128u, 64u, ..., 1u, then write y_out[row] = ssum[0] on tid == 0u.
```
