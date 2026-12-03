In `online_softmax_merge`, handle `d_a == 0` and `d_b == 0` before subtracting `m_a - m` so `-inf - (-inf)` never appears. In the WGSL kernel, why can a single workgroup of 256 threads handle a row of length `N = 2048` without launching extra workgroups?

---

Each thread `tid = lid.x` loops `for (var col = tid; col < dims.cols; col += 256u)` to compute its local `(m_local, d_local)` pair using `m_new = max(m_local, v)` and rescaling `d_local` by `exp(m_local - m_new)` whenever `d_local > 0.0`. Store `smax[tid] = m_local` and `ssum[tid] = d_local`, then halve `s` from `128u` down to `1u` with `workgroupBarrier()` after every step, merging `(smax[tid], ssum[tid])` and `(smax[tid + s], ssum[tid + s])`.

---

The shared-memory online merge tree reduction is:

```wgsl
var s: u32 = 128u;
loop {
    if (s == 0u) { break; }
    if (tid < s) {
        let m_a = smax[tid];
        let d_a = ssum[tid];
        let m_b = smax[tid + s];
        let d_b = ssum[tid + s];
        let m_new = max(m_a, m_b);
        var d_new: f32 = 0.0;
        if (d_a > 0.0) { d_new = d_new + d_a * exp(m_a - m_new); }
        if (d_b > 0.0) { d_new = d_new + d_b * exp(m_b - m_new); }
        smax[tid] = m_new;
        ssum[tid] = d_new;
    }
    workgroupBarrier();
    s = s >> 1u;
}
```
