Why does unpadded Blelloch indexing (`idx_a = offset * (2 * lid + 1) - 1`) trigger 16-way bank conflicts at `offset = 16`, and how does keeping `block_sums` in a `WGPUBuffer` avoid extra readbacks on multi-block inputs?

---

Shifting every 32-word chunk by 1 via `idx + (idx >> 5)` spreads power-of-two strides across distinct banks on a 512-element block (`var<workgroup> temp: array<f32, 528>`). For `N > 512`, allocate `out_buf` and `sums_buf` with `gpu_ctx.alloc`, run the block scan to fill `sums_buf`, run the same Blelloch shader with `inclusive = 0` on `sums_buf` to produce `offsets_buf`, dispatch a small shader that adds `offsets_buf[wid.x]` to each element of block `wid.x`, and call `out_buf.read()` once at the end.

---

Inside the WGSL Blelloch shader, the up-sweep, root clear, and down-sweep loops are:

```wgsl
var offset: u32 = 1u;
var d: u32 = 256u;
while (d > 0u) {
    workgroupBarrier();
    if (lid < d) {
        let idx_a = offset * (2u * lid + 1u) - 1u;
        let idx_b = offset * (2u * lid + 2u) - 1u;
        temp[cfo(idx_b)] = temp[cfo(idx_b)] + temp[cfo(idx_a)];
    }
    offset = offset << 1u;
    d = d >> 1u;
}
workgroupBarrier();
if (lid == 0u) {
    if (params.write_sums != 0u) {
        block_sums[wid.x] = temp[cfo(511u)];
    }
    temp[cfo(511u)] = 0.0;
}
d = 1u;
while (d < 512u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (lid < d) {
        let idx_a = offset * (2u * lid + 1u) - 1u;
        let idx_b = offset * (2u * lid + 2u) - 1u;
        let ca = cfo(idx_a);
        let cb = cfo(idx_b);
        let t = temp[ca];
        temp[ca] = temp[cb];
        temp[cb] = temp[cb] + t;
    }
    d = d << 1u;
}
workgroupBarrier();
```
