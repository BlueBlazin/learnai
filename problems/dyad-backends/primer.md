In this module you build two new `dyad.Device` backends in one growing file (`backends.py`) across 10 lessons: a vectorized NumPy backend (upgraded with contiguous and coalesced fast paths) and a WebGPU backend powered by WGSL compute shaders. Neither `dyad` nor `nabla` changes by a single line. When the final lesson is accepted, the exact same `dyad` and `nabla` code runs on `"python"`, `"numpy"`, and `"webgpu"`:

```python
import dyad as dd
import backends  # registers "numpy" and "webgpu" with dyad

# 1. Identical strided broadcast + transpose + matmul across all three devices
for dev in ("python", "numpy", "webgpu"):
    a = dd.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dd.float32, device=dev)
    b = dd.tensor([10.0, 20.0, 30.0], dtype=dd.float32, device=dev)
    c = (a + b).mT @ a
    # c.tolist() == [[67.0, 92.0, 117.0], [122.0, 169.0, 216.0], [177.0, 246.0, 315.0]]

# 2. Moving tensors across backends with .to(device)
x_py = dd.tensor([[1.0, -2.0], [3.0, 4.0]], dtype=dd.float32, device="python")
x_np = x_py.to("numpy")
x_gpu = x_np.to("webgpu")
(x_gpu * 2.0).sum(dim=1).to("python").tolist()  # [-2.0, 14.0]

# 3. Unmodified nabla trains an RNN language model on each backend
for dev in ("python", "numpy", "webgpu"):
    _, losses = backends.train_rnn_on_device(
        [0, 1, 2, 3, 1, 2, 0, 3], vocab_size=4, embed_dim=6, hidden_dim=8,
        steps=20, lr=0.08, seed=0, device=dev,
    )
    round(losses[0], 4), round(losses[-1], 4)  # (1.4923, 0.052) on all three
```

`dyad-backends` is a fresh chain (`backends`) written against the provided reference `dyad` library (`import dyad as dd`). Part A (lessons 1 to 5) runs on any CPU using NumPy. Part B (lessons 6 to 10) targets WebGPU through `wgpu` and WGSL compute shaders.

![The four lesson groups that build the NumPy backend, contiguous fast paths, and WebGPU compute shaders.](assets/module-map.svg)

## 1. The device contract

`dyad` splits tensor computing in two: the front end owns metadata (shapes, strides, broadcasting, dtype promotion, view rules), and a `Device` owns storage buffers and kernels. Every kernel receives `dd.View(buffer, offset, shape, strides)` records and writes in place into its destination buffer without allocating or returning a tensor.

| surface | methods | what the front end guarantees |
|---|---|---|
| memory | `allocate`, `upload`, `download`, `read`, `write`, `supports` | a buffer holds `n` elements of one dtype and knows its dtype; nothing outside the device indexes a buffer |
| elementwise | `fill`, `copy`, `unary`, `binary`, `where` | all operand views share one `shape` (broadcasting is already done with stride 0) and matching dtypes except `copy` casts and comparisons/`isnan` write `bool` |
| reductions and `matmul` | `reduce`, `matmul` | `reduce` receives `dst` with `src.shape` and stride 0 on reduced axes, already initialized to the identity; `matmul` always receives 3-D views `(B, n, m) @ (B, m, p) -> (B, n, p)` |
| flat-position indexing | `take`, `put`, `put_add` | a whole buffer plus two views of one shape; `positions` is an `int64` view of flat storage indices |

Registering a device (`dd.register_device(NumpyDevice())`) plugs it into `dd.device("numpy")`, `dd.tensor(..., device="numpy")`, factories, and `Tensor.to("numpy")` automatically. Because `nabla` builds every forward and backward formula out of `dyad` operations, any conforming `Device` runs autograd and model training unchanged.

## 2. The lessons

| group | lessons | what you build |
|---|---|---|
| Part A: NumPy backend | 1 to 4 | `NumpyDevice` over flat 1-D NumPy buffers: `_view_positions`, memory ops, `fill`, `copy`; `_np_unary`, `_np_binary`, `unary`, `binary`, `where`; `reduce` via unbuffered `ufunc.at` and batched `matmul`; `take`, `put`, `put_add`, and full `dyad` conformance |
| Part A: Fast paths | 5 | `is_contiguous`, `coalesce_axes`, `as_numpy_view`, and `FastNumpyDevice` skipping position arrays on contiguous and coalesced views, benchmarked against `NumpyDevice` |
| Part B: WebGPU shaders | 6 to 9 | `WebGPUDevice` and `WebGPUBuffer` (32-bit GPU dtypes, upload and readback); strided broadcast `binary` WGSL compute shader with packed metadata and pipeline caching; templated `fill`, `copy`, `unary`, `where`; race-free `reduce` and batched `matmul` in WGSL |
| Part B: GPU training | 10 | `take`, `put`, and atomic `put_add` in WGSL, plus `train_rnn_on_device` running unmodified `nabla` on the GPU |

## 3. How the lessons work

- **One growing file.** Your solution is the single `backends.py` file. Each lesson seeds from your accepted file of the previous lesson, and every submit reruns all earlier lessons in the chain as regression checks.
- **Provided `dyad`.** `import dyad as dd` loads the complete reference `dyad` library in your solution, in tests, and in the scratchpad.
- **Oracles.** Every kernel is checked both directly through `Device` calls and end-to-end through `dd.tensor(..., device="numpy")` against `dyad`'s `"python"` device and PyTorch 2.15 across all supported dtypes, non-contiguous views, aliasing, and IEEE edge cases.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference implementation of that lesson's piece and continue. The lesson then shows as adopted, not solved.
