Why does a 32x32 unpadded tile suffer a 32-way bank conflict on column reads, and how does adding one extra column per row shift adjacent rows across banks? For the WGSL transpose, keep `lid.x` as the fastest-varying index for both the global read from `src` and the global write to `dst`.

---

In `shared_tile_word_index`, return `row * (tile_dim + 1) + col` after checking `tile_dim > 0` and `0 <= row, col < tile_dim`. In `transpose_wgsl`, declare `var<workgroup> tile: array<array<f32, 17>, 16>;`, read `tile[lid.y][lid.x]` from `(wid.x * 16 + lid.x, wid.y * 16 + lid.y)` guarded by `y_in < dims.rows && x_in < dims.cols`, call `workgroupBarrier()` unconditionally, and write `tile[lid.x][lid.y]` to `(wid.y * 16 + lid.x, wid.x * 16 + lid.y)` guarded by `y_out < dims.cols && x_out < dims.rows`.

---

The core WGSL kernel body is:

```wgsl
var<workgroup> tile: array<array<f32, 17>, 16>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let x_in = wid.x * 16u + lid.x;
    let y_in = wid.y * 16u + lid.y;
    if (y_in < dims.rows && x_in < dims.cols) {
        tile[lid.y][lid.x] = src[y_in * dims.cols + x_in];
    }
    workgroupBarrier();
    let x_out = wid.y * 16u + lid.x;
    let y_out = wid.x * 16u + lid.y;
    if (y_out < dims.cols && x_out < dims.rows) {
        dst[y_out * dims.rows + x_out] = tile[lid.x][lid.y];
    }
}
```
