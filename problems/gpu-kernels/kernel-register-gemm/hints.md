With 256 threads (`@workgroup_size(16, 16, 1)`) loading a `64x16` tile of `A` and a `16x64` tile of `B`, each tile has 1,024 floats (256 `vec4<f32>` values), so thread `tid = lid.y * 16 + lid.x` loads exactly 4 contiguous floats of `A` at row `tid / 4`, col `(tid % 4) * 4`, and 4 contiguous floats of `B` at row `tid / 16`, col `(tid % 16) * 4`.

---

Keep four `vec4<f32>` accumulators (`c0, c1, c2, c3`) per thread for output rows `wid.y * 64 + lid.y * 4 + 0..3` and output columns `wid.x * 64 + lid.x * 4 + 0..3`. Dispatch a fast `array<vec4<f32>>` shader when `K % 4 == 0 and N % 4 == 0` (256 `vec4` slots each in `tile_a` and `tile_b`) and a bounds-checked `array<f32>` shader with the same `64x64x16` block tiling and `vec4<f32>` accumulators for unaligned shapes.

---

The inner outer-product accumulation in the `vec4<f32>` aligned shader is:

```wgsl
let tr = lid.y * 4u;
let tc4 = lid.x;
for (var k4: u32 = 0u; k4 < 4u; k4 = k4 + 1u) {
    let a0 = tile_a[(tr + 0u) * 4u + k4];
    let a1 = tile_a[(tr + 1u) * 4u + k4];
    let a2 = tile_a[(tr + 2u) * 4u + k4];
    let a3 = tile_a[(tr + 3u) * 4u + k4];
    let kb = k4 * 4u;
    let b0 = tile_b[(kb + 0u) * 16u + tc4];
    let b1 = tile_b[(kb + 1u) * 16u + tc4];
    let b2 = tile_b[(kb + 2u) * 16u + tc4];
    let b3 = tile_b[(kb + 3u) * 16u + tc4];

    c0 = fma(vec4<f32>(a0.x), b0, c0);
    c0 = fma(vec4<f32>(a0.y), b1, c0);
    c0 = fma(vec4<f32>(a0.z), b2, c0);
    c0 = fma(vec4<f32>(a0.w), b3, c0);
    // repeat for c1 with a1, c2 with a2, c3 with a3
}
```
