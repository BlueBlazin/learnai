In the forward kernel, each workgroup owns one row and needs both `h` and `sum(h^2)` before computing `y`. How can a 256-thread workgroup handle rows with `D = 1024` in one dispatch without losing the sum of squares?

---

Use a strided loop `for (var col = tid; col < params.cols; col += 256u)` to compute `h_val = x_in[base + col] + res_in[base + col]`, store `h_out[base + col] = h_val`, and accumulate `sum_sq += h_val * h_val`. After a shared-memory tree reduction on `ssum[256]`, compute `rstd = inverseSqrt(ssum[0] / f32(params.cols) + params.eps)` and run a second strided loop writing `y_out[base + col] = h_out[base + col] * rstd * weight[col]`. In backward, reduce both `sum(h^2)` and `sum(dy * weight * h)` in the same tree-reduction loop using two `var<workgroup>` arrays.

---

The backward per-row kernel computes `dx` and per-row partial `dweight`:

```wgsl
let inv_d = 1.0 / f32(params.cols);
let rstd = inverseSqrt(sh2[0] * inv_d + params.eps);
let coeff = (rstd * rstd * inv_d) * sdot[0];

for (var col: u32 = tid; col < params.cols; col = col + 256u) {
    let h_val = h_in[base + col];
    let dy_val = dy_in[base + col];
    let w_val = weight[col];
    dx_out[base + col] = rstd * (dy_val * w_val - coeff * h_val);
    dw_partial[base + col] = dy_val * h_val * rstd;
}
```

Then dispatch a second kernel with `workgroups = ((cols + 255) // 256, 1, 1)` where thread `col = gid.x` sums `dw_partial[r * cols + col]` over `r = 0 .. rows - 1` into `dweight[col]`.
