In `two_pass_reduce_sum`, why does pass 2 need a strided `while (idx < params.n)` loop over `partials` instead of assuming `pass1 <= 512`? And in `privatized_atomic_sum_i32`, which thread inside each workgroup should call `atomicAdd`?

---

Using a strided loop `idx = lid; while (idx < params.n) { acc += partials[idx]; idx += 256u; }` in pass 2 lets a single workgroup reduce any number of pass-1 partials without launching a third pass. In `privatized_atomic_sum_i32`, reduce each workgroup's 512 elements in `var<workgroup> sdata: array<i32, 256>`, then let only `lid == 0u` call `atomicAdd(&out_sum[0], sdata[0])` and `atomicAdd(&atomic_count[0], 1u)`.

---

In the privatized atomic WGSL shader, declare the output and counter buffers as atomic arrays and emit one atomic update per workgroup:

```wgsl
@group(0) @binding(0) var<storage, read> src: array<i32>;
@group(0) @binding(1) var<storage, read_write> out_sum: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> atomic_count: array<atomic<u32>>;
@group(0) @binding(3) var<uniform> params: Params;

// ... after sequential tree reduction in var<workgroup> sdata: array<i32, 256> ...
if (lid == 0u) {
    atomicAdd(&out_sum[0], sdata[0]);
    atomicAdd(&atomic_count[0], 1u);
}
```
