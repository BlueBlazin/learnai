Start with `_extract_matmul_and_epilogue(kernel)`: check `kernel.nodes` is non-empty and `kernel.node_map[kernel.nodes[0]].op == "matmul"` (else raise `GraphError`), and return `(kernel.nodes[0], list(kernel.nodes[1:]))`. Keep this exact name because the given `_matmul_geometry` calls it.

---

In `emit_matmul_wgsl` and `pack_matmul_params`, keep `Params` fields in identical order: the 14 geometry words `["M", "N", "K", "h_count", "a_off", "a_s0", "a_s1", "a_rs", "a_cs", "b_off", "b_s0", "b_s1", "b_rs", "b_cs"]`, then dynamic view fields for each unique external non-const operand of `epilogue` (indexed by `"idx"` over `kernel.output_shape`), then `out{oi}_off` for each output in `kernel.outputs`.

---

Inside `fn main` (`@workgroup_size(16, 16, 1)`), map `row = wid.y * 16u + lid.y`, `col = wid.x * 16u + lid.x`, `b_idx = wid.z / params.h_count`, `h_idx = wid.z % params.h_count`. Loop `ti` from `0u` to `(params.K + 15u) / 16u`: load `tile_a` using `a_base + row * params.a_rs + ak * params.a_cs` (zero if out of bounds), load `tile_b` using `b_base + bk * params.b_rs + col * params.b_cs` (zero if out of bounds), call `workgroupBarrier()`, accumulate `fma(tile_a[lid.y * 16u + kk], tile_b[kk * 16u + lid.x], acc)` for `kk = 0u..15u`, and call a second `workgroupBarrier()`.

---

After the `ti` loop, wrap the epilogue and output writes inside `if (row < params.M && col < params.N)` with `let idx: u32 = wid.z * params.M * params.N + row * params.N + col;`. Seed `expr_map[mm_name] = "acc"`, read each external epilogue operand via `_dynamic_view_wgsl`, emit each epilogue node via `_wgsl_op_expr`, and store outputs to `arena[params.out{oi}_off + idx]`. In `pack_matmul_params`, launch `(max(1, (n + 15) // 16), max(1, (m + 15) // 16), max(1, batch_count))`.
