Notice that `arr.T` in NumPy returns a Fortran-ordered view whose underlying memory is still AoS. How do you materialize a truly contiguous `(C, N)` layout in memory? And in the WGSL shader, which coordinate (`gid.x` or `gid.y`) should index the contiguous `N` dimension?

---

Use `np.ascontiguousarray(arr.T, dtype=np.float32)` for `aos_to_soa`. In `warp_channel_byte_addrs`, loop `lane` from `0` to `warp_size - 1`, compute `item = warp_id * warp_size + lane`, and multiply the flat element index (`channel * n_items + item` for SoA, or `item * n_channels + channel` for AoS) by `elem_bytes` whenever `item < n_items`.

---

Use a 2-D grid `((n_items + 63) // 64, n_channels, 1)` with `@workgroup_size(64, 1, 1)` so `gid.x` indexes `item` and `gid.y` indexes `channel`:

```wgsl
struct Params { n_channels: u32, n_items: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> x_soa: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x;
    let ch = gid.y;
    if (ch < params.n_channels && item < params.n_items) {
        let idx = ch * params.n_items + item;
        out[idx] = x_soa[idx] * scales[ch];
    }
}
```
