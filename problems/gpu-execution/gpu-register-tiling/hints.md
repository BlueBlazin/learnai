How does a single WGSL thread decide whether its 4-element chunk `[base, base + 3]` can take the `vec4<f32>` fast path or must fall back to a scalar tail loop?

---

Compute `let base = gid.x * 4u;`. When `base + 3u < params.n`, all four indices `base`, `base + 1u`, `base + 2u`, and `base + 3u` are in bounds, so you can pack `vec4<f32>` operands, compute `max(fma(av, xv, bv), vec4<f32>(0.0))`, and store all four outputs. Otherwise loop `var k = base; while (k < params.n)` with scalar `max(fma(a[k], x[k], bias[k]), 0.0)`.

---

The core WGSL body for `@workgroup_size(256, 1, 1)` is:

```wgsl
let base = gid.x * 4u;
if (base + 3u < params.n) {
    let av = vec4<f32>(a[base], a[base + 1u], a[base + 2u], a[base + 3u]);
    let xv = vec4<f32>(x[base], x[base + 1u], x[base + 2u], x[base + 3u]);
    let bv = vec4<f32>(bias[base], bias[base + 1u], bias[base + 2u], bias[base + 3u]);
    let yv = max(fma(av, xv, bv), vec4<f32>(0.0));
    out[base] = yv.x;
    out[base + 1u] = yv.y;
    out[base + 2u] = yv.z;
    out[base + 3u] = yv.w;
} else {
    var k = base;
    while (k < params.n) {
        out[k] = max(fma(a[k], x[k], bias[k]), 0.0);
        k = k + 1u;
    }
}
```
