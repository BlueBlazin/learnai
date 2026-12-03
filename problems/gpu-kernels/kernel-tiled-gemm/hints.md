Remember that `wid.x` tiles columns `N` while `wid.y` tiles rows `M`, so `tiled_gemm_grid(m, n, tile)` returns `(ceil(n / tile), ceil(m / tile), 1)`. Inside the WGSL `t` loop, why must out-of-bounds threads explicitly write `0.0` into `tile_a` and `tile_b`?

---

Declare two shared arrays of 16x16 (or `+1`-padded 16x17) floats in `var<workgroup>`, compute `num_tiles = (dims.k + 15u) / 16u`, and loop `t` from `0u` to `num_tiles`. On each step, load `a_buf[row * dims.k + t * 16u + lid.x]` and `b_buf[(t * 16u + lid.y) * dims.n + col]` with `0.0` fallback when out of bounds, call `workgroupBarrier()`, accumulate `for (var i = 0u; i < 16u; i++) { acc = fma(tile_a[...], tile_b[...], acc); }`, and call `workgroupBarrier()` again before the next tile.

---

The core WGSL tiled loop is:

```wgsl
let num_tiles = (dims.k + 15u) / 16u;
for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
    let a_col = t * 16u + lid.x;
    let b_row = t * 16u + lid.y;
    var va: f32 = 0.0;
    if (row < dims.m && a_col < dims.k) {
        va = a_buf[row * dims.k + a_col];
    }
    var vb: f32 = 0.0;
    if (b_row < dims.k && col < dims.n) {
        vb = b_buf[b_row * dims.n + col];
    }
    tile_a[lid.y * 17u + lid.x] = va;
    tile_b[lid.y * 17u + lid.x] = vb;
    workgroupBarrier();
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        acc = fma(tile_a[lid.y * 17u + i], tile_b[i * 17u + lid.x], acc);
    }
    workgroupBarrier();
}
if (row < dims.m && col < dims.n) {
    c_buf[row * dims.n + col] = acc;
}
```
