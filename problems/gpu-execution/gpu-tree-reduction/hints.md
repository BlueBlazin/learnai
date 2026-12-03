In `reduction_step_accesses`, how do you check that an integer `n` is a power of two using bitwise arithmetic? And in `block_reduce_sum`, if a row has `N = 512` elements and `@workgroup_size(256)`, how does each thread fold elements beyond index `255` before storing to `sdata[lid]`?

---

`n > 0 and (n & (n - 1)) == 0` checks for a power of two. In the WGSL shader, let each thread `lid` loop `var idx = lid; while (idx < params.n_cols) { acc += src[base + idx]; idx += 256u; }`, store `sdata[lid] = acc; workgroupBarrier();`, and then halve `s` from `128u` down to `1u` with `if (lid < s) { sdata[lid] += sdata[lid + s]; }` followed by an unconditional `workgroupBarrier()`.

---

The WGSL reduction loop is:

```wgsl
var acc: f32 = 0.0;
let base = row * params.n_cols;
var idx = lid;
while (idx < params.n_cols) {
    acc = acc + src[base + idx];
    idx = idx + 256u;
}
sdata[lid] = acc;
workgroupBarrier();

var s: u32 = 128u;
while (s > 0u) {
    if (lid < s) {
        sdata[lid] = sdata[lid] + sdata[lid + s];
    }
    workgroupBarrier();
    s = s >> 1u;
}
if (lid == 0u) {
    out[row] = sdata[0];
}
```
