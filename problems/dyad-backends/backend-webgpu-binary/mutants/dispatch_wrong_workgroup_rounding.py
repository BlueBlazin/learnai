# BUG: _dispatch uses floor division max(1, count // _WORKGROUP_SIZE) instead of ceiling division, dropping tail elements.
# ruff: noqa: F821


class WebGPUDevice(dd.Device):
    def _dispatch(self, pipeline, read_buffers, write_buffer, meta_bytes, count):
        if count == 0:
            return
        dev = self._ensure_device()
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        meta_buf = dev.create_buffer_with_data(data=meta_bytes, usage=wgpu.BufferUsage.STORAGE)
        encoder = dev.create_command_encoder()
        bound_reads = []
        aliases = {}
        for buf in read_buffers:
            gpu = buf.gpu_buffer
            if gpu is write_buffer.gpu_buffer:
                tmp = aliases.get(id(gpu))
                if tmp is None:
                    tmp = dev.create_buffer(size=gpu.size, usage=usage)
                    encoder.copy_buffer_to_buffer(gpu, 0, tmp, 0, gpu.size)
                    aliases[id(gpu)] = tmp
                bound_reads.append(tmp)
            else:
                bound_reads.append(gpu)
        all_bufs = [*bound_reads, write_buffer.gpu_buffer, meta_buf]
        entries = [
            {"binding": idx, "resource": {"buffer": b, "offset": 0, "size": b.size}}
            for idx, b in enumerate(all_bufs)
        ]
        bind_group = dev.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=entries)
        wg = max(1, count // _WORKGROUP_SIZE)
        gx, gy = (wg, 1) if wg <= 65535 else (65535, (wg + 65534) // 65535)
        pass_enc = encoder.begin_compute_pass()
        pass_enc.set_pipeline(pipeline)
        pass_enc.set_bind_group(0, bind_group)
        pass_enc.dispatch_workgroups(gx, gy, 1)
        pass_enc.end()
        dev.queue.submit([encoder.finish()])
        self.dispatches += 1
