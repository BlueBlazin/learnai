# BUG: compile_plan always allocates a fresh arena GPUBuffer even when a large-enough arena_buf is supplied for reuse.
# ruff: noqa: F821


class ArenaRuntime:
    def compile_plan(
        self,
        plan,
        weights=None,
        *,
        weights_buf=None,
        weight_offsets=None,
        weight_bytes=None,
        arena_buf=None,
    ):
        liveness = compute_liveness(plan)
        arena_plan = plan_arena(liveness, align=256)

        if weights_buf is None:
            w_dict = weights or {}
            w_offsets = {}
            w_chunks = []
            cursor = 0
            for inp in plan.graph.inputs:
                if not plan.graph.nodes[inp].attrs.get("is_weight", False):
                    continue
                if inp not in w_dict:
                    raise GraphError(f"missing weight array for {inp!r}")
                arr = np.ascontiguousarray(w_dict[inp], dtype=np.float32).reshape(-1)
                aligned_bytes = align_up(max(arr.nbytes, 4), 256)
                pad_elems = (aligned_bytes - arr.nbytes) // 4
                if pad_elems > 0:
                    arr = np.concatenate([arr, np.zeros(pad_elems, dtype=np.float32)])
                w_offsets[inp] = cursor
                w_chunks.append(arr)
                cursor += aligned_bytes
            w_total = max(256, cursor)
            w_flat = np.concatenate(w_chunks) if w_chunks else np.zeros(64, dtype=np.float32)
            weights_buf = self.device.create_buffer(
                size=w_total,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            )
            self.device.queue.write_buffer(weights_buf, 0, w_flat)
            weight_offsets = w_offsets
            weight_bytes = w_total

        # Bug: always allocate a fresh arena buffer instead of reusing arena_buf
        arena_needed = max(256, arena_plan.total_bytes)
        arena_buf = self.device.create_buffer(
            size=arena_needed,
            usage=(
                wgpu.BufferUsage.STORAGE
                | wgpu.BufferUsage.COPY_SRC
                | wgpu.BufferUsage.COPY_DST
            ),
        )
        self.stats.arena_allocations += 1

        wgsl_sources = []
        pipelines = []
        workgroups = []
        raw_params = []
        for kernel in plan.kernels:
            wgsl = _emit_kernel_wgsl(kernel)
            pipeline = self.get_pipeline(wgsl)
            p_bytes, wg = _pack_kernel_params(kernel, arena_plan.offsets, weight_offsets)
            wgsl_sources.append(wgsl)
            pipelines.append(pipeline)
            workgroups.append(wg)
            raw_params.append(p_bytes)

        uniform_stride = max(256, max((align_up(len(b), 256) for b in raw_params), default=256))
        total_u_bytes = max(256, uniform_stride * max(1, len(raw_params)))
        u_blob = bytearray(total_u_bytes)
        for idx, p_bytes in enumerate(raw_params):
            start = idx * uniform_stride
            u_blob[start : start + len(p_bytes)] = p_bytes
        uniform_buf = self.device.create_buffer(
            size=total_u_bytes,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        self.device.queue.write_buffer(uniform_buf, 0, bytes(u_blob))

        bind_groups = []
        for idx, (_pipeline, p_bytes) in enumerate(zip(pipelines, raw_params)):
            bind_groups.append(
                self.device.create_bind_group(
                    layout=self._bgl,
                    entries=[
                        {"binding": 0, "resource": {"buffer": arena_buf, "offset": 0, "size": arena_buf.size}},
                        {"binding": 1, "resource": {"buffer": weights_buf, "offset": 0, "size": weight_bytes}},
                        {
                            "binding": 2,
                            "resource": {
                                "buffer": uniform_buf,
                                "offset": idx * uniform_stride,
                                "size": max(16, len(p_bytes)),
                            },
                        },
                    ],
                )
            )

        self.stats.arena_bytes = arena_plan.total_bytes
        self.stats.naive_bytes = arena_plan.naive_bytes
        return CompiledGraph(
            plan=plan,
            liveness=liveness,
            arena_plan=arena_plan,
            weight_offsets=weight_offsets,
            weight_bytes=weight_bytes,
            wgsl_sources=wgsl_sources,
            pipelines=pipelines,
            workgroups=workgroups,
            uniform_bytes=bytes(u_blob),
            uniform_stride=uniform_stride,
            arena_buf=arena_buf,
            weights_buf=weights_buf,
            uniform_buf=uniform_buf,
            bind_groups=bind_groups,
        )
