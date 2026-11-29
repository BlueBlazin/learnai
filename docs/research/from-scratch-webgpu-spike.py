import time, struct, array
import wgpu
print("wgpu", wgpu.__version__)
adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
print("adapter", adapter.info.get("device"), adapter.info.get("backend_type"), adapter.info.get("adapter_type"))
device = adapter.request_device_sync()
n = 12
a = array.array("f", [float(i) for i in range(24)])   # storage of a (2,3,4) tensor
b = array.array("f", [10.0, 20.0, 30.0, 40.0])          # storage of a (4,) tensor, broadcast
# strided binary add: out shape (3,2,4) = a.permute(1,0,2) + b
shader = """
struct Meta { ndim: u32, size: u32, a_off: u32, b_off: u32,
              shape: array<u32, 8>, a_str: array<u32, 8>, b_str: array<u32, 8> };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@group(0) @binding(3) var<storage, read> M: Meta;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= M.size) { return; }
  var rem = i; var pa = M.a_off; var pb = M.b_off;
  for (var d: i32 = i32(M.ndim) - 1; d >= 0; d--) {
    let k = rem % M.shape[d]; rem = rem / M.shape[d];
    pa += k * M.a_str[d]; pb += k * M.b_str[d];
  }
  O[i] = A[pa] + B[pb];
}
"""
def pad8(xs): return list(xs) + [0] * (8 - len(xs))
shape = (3, 2, 4); a_str = (4, 12, 1); b_str = (0, 0, 1)
meta = struct.pack("4I8I8I8I", 3, 24, 0, 0, *pad8(shape), *pad8(a_str), *pad8(b_str))
U = wgpu.BufferUsage
def buf(data, usage): return device.create_buffer_with_data(data=data, usage=usage)
A = buf(a.tobytes(), U.STORAGE); B = buf(b.tobytes(), U.STORAGE)
O = device.create_buffer(size=24 * 4, usage=U.STORAGE | U.COPY_SRC)
M = buf(meta, U.STORAGE)
t0 = time.perf_counter()
module = device.create_shader_module(code=shader)
pipeline = device.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
bg = device.create_bind_group(layout=pipeline.get_bind_group_layout(0), entries=[
    {"binding": i, "resource": {"buffer": x, "offset": 0, "size": x.size}} for i, x in enumerate([A, B, O, M])])
enc = device.create_command_encoder()
p = enc.begin_compute_pass(); p.set_pipeline(pipeline); p.set_bind_group(0, bg); p.dispatch_workgroups(1); p.end()
device.queue.submit([enc.finish()])
out = device.queue.read_buffer(O).cast("f").tolist()
print("first run ms", round((time.perf_counter() - t0) * 1000, 2))
import itertools
want = [a[j * 12 + i * 4 + k] + b[k] for i in range(3) for j in range(2) for k in range(4)]
print("match", out == want, out[:8])
t0 = time.perf_counter()
for _ in range(200):
    enc = device.create_command_encoder()
    p = enc.begin_compute_pass(); p.set_pipeline(pipeline); p.set_bind_group(0, bg); p.dispatch_workgroups(1); p.end()
    device.queue.submit([enc.finish()])
device.queue.read_buffer(O)
print("200 dispatches + 1 readback ms", round((time.perf_counter() - t0) * 1000, 2))
t0 = time.perf_counter()
for _ in range(50): device.queue.read_buffer(O)
print("readback each ms", round((time.perf_counter() - t0) * 1000 / 50, 3))
print("features f64?", "shader-f64" in adapter.features, sorted(adapter.features)[:12])
