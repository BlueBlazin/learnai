Start with `_wgsl_op_expr`: map each unary op (`neg`, `exp`, `log`, `sqrt`, `rsqrt`, `silu`, `relu`, `tanh`), binary op (`add`, `sub`, `mul`, `div`, `pow`, `gt`, `lt`, `eq`), `"contiguous"`, and `"where"`. Remember two WGSL specifics: call `forge_pow(a, b)` for `"pow"`, and emit `select(b, a, c)` (false branch first, true branch second, condition last) for `"where"`.

---

In `emit_elementwise_wgsl`, build `fields = ["numel"]` and loop over `_ordered_external_operands(kernel)`. For each operand, pick `"weights"` when `kernel.input_roots[op] in kernel.weight_inputs` and `"arena"` otherwise, call `_view_axis_plan(vd, kernel.output_shape)`, and call `_dynamic_view_wgsl(buf, f"in{i}", mode, len(axes), "idx", fields)` to get the WGSL read expression while appending its uniform fields.

---

In `pack_elementwise_params`, match the exact field order of `emit_elementwise_wgsl`: start with `[numel]`, append `_pack_dynamic_view_u32s(byte_off // 4, kernel.input_views[op], kernel.output_shape)` for each operand in `_ordered_external_operands(kernel)`, then append `arena_offsets[out] // 4` for each output. Pad with `_pad_uniform_u32s(words)` and compute `gx = max(1, (numel + _WGSL_WORKGROUP_SIZE - 1) // _WGSL_WORKGROUP_SIZE)`.

---

In `run_wgsl_kernel`, acquire the cached device with `get_wgpu_device()` and layouts with `_create_forge_layouts(device)`. Ensure `arena_buf`, `weights_buf` (with a 4-float fallback when empty), and `params_buf` are at least 16 bytes, write all three buffers, create the shader module, pipeline (`entry_point="main"`), and bind group, record one compute pass with `dispatch_workgroups(*workgroups)`, submit, and read back `arena_arr.nbytes` from `arena_buf`.
