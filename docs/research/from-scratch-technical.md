# Build-it-from-scratch course: technical research

Date: 2026-11-29. Versions checked: NumPy 2.5.4 and PyTorch 2.15.0 (the versions pinned in `docs/VERSIONS.md` and installed in `python/.venv`), Python 3.15.2. PyTorch "stable" docs currently redirect to 2.15. Source quotes are from the `main` branches of `numpy/numpy` and `pytorch/pytorch` fetched today.

How to read the evidence tags:

- **[SRC]** read in source code today (file and function named).
- **[DOC]** read in official docs today (URL given).
- **[RUN]** observed by running code today on NumPy 2.5.4 / torch 2.15.0 / CPython 3.15.2 (Apple M1 Max).
- **UNVERIFIED** not confirmed against a primary source; from memory or a secondary source.

---

## A. How real tensor libraries work

### A1. Data model

A tensor is a small metadata record over a flat buffer. Element at multi-index `(i0, ..., i_{n-1})` lives at

```
position = offset + sum_k i_k * strides[k]
```

| Field | NumPy | PyTorch |
|---|---|---|
| Buffer | raw bytes owned by some object; `PyArrayObject.data` points at the *first element of this array* (so the offset is folded into the pointer) | `Storage` (a typed 1-D buffer, refcounted, shared by views) |
| Offset | implicit in `data` pointer; visible in Python only via `ndarray(buffer=..., offset=...)` | explicit `storage_offset()`, in elements |
| Shape | `shape` | `size()` |
| Strides | **bytes** per step, may be negative or 0 | **elements** per step, >= 0 (0 allowed, negative not) |
| Dtype | `dtype` (itemsize, byte order, kind) | `dtype` |
| Ownership | `base` attribute: the object that owns the memory; `flags.owndata` | `_base` (root tensor of a view), `is_view`-style internals; views share the `Storage` and the version counter |

- [DOC] NumPy internals: the metadata holds element size, start offset in the buffer, number and size of dimensions, "the separation between elements for each dimension (the stride). This does not have to be a multiple of the element size", byte order, read-only flag, dtype. A view is "a new array metadata object that uses the same data buffer". https://numpy.org/doc/stable/dev/internals.html
- [DOC] NumPy ndarray reference gives the offset formula `n_offset = sum_k s_k n_k` and notes strides of size-1 or size-0 dimensions are never used and may be arbitrary. https://numpy.org/doc/stable/reference/arrays.ndarray.html
- [DOC] PyTorch views: "View tensor shares the same underlying data with its base tensor... No data movement occurs when creating a view, view tensor just changes the way it interprets the same data." https://docs.pytorch.org/docs/2.15/tensor_view.html . That page points to ezyang's internals post for the storage/offset/sizes/strides picture: http://blog.ezyang.com/2019/05/pytorch-internals/ (UNVERIFIED today; not re-fetched).
- [RUN] `np.arange(24.).reshape(2,3,4).strides == (96, 32, 8)`; `torch.arange(24.).reshape(2,3,4).stride() == (12, 4, 1)`. Same layout, bytes vs elements.
- [RUN] Base tracking collapses chains: in NumPy `n[::2].base is n.base` when `n` is itself a view (the base is the memory owner, not the immediate parent). In PyTorch `v._base` is the root tensor, not the intermediate view.

A faithful library needs: a storage object separate from the tensor, `offset`, `shape`, `strides`, and a `base`/owner link. Strides in elements (PyTorch style) are the simpler choice for a float-only library; one short exercise converting to byte strides (`element_stride * itemsize`) covers the NumPy convention.

### A2. Contiguity

C-contiguous means the logical row-major order equals increasing memory order with no gaps:

```
strides[-1] == itemsize            (1 in PyTorch)
strides[i]  == shape[i+1] * strides[i+1]
```

Both libraries ignore size-1 dimensions in this test and treat empty tensors as contiguous.

- [SRC] NumPy `_UpdateContiguousFlags` in `numpy/_core/src/multiarray/flagsobject.c`. Comment: "When a dimension has length 1, its stride is never used and thus has no effect on the memory layout. The above rules thus only apply when ignoring all size 1 dimensions." Loop: walk dims from last to first with `sd = itemsize`; if `dim == 0` both flags true; if `dim != 1` require `strides[i] == sd` then `sd *= dim`. F-contiguity is the mirror image walking first to last.
- [SRC] PyTorch `_compute_contiguous` in `c10/core/Contiguity.h`:

```cpp
if (numel == 0) return true;
T expected_stride = 1;
for (int64_t d = sizes.size() - 1; d >= 0; d--) {
  if (sizes[d] == 1) continue;
  if (strides[d] != expected_stride) return false;
  expected_stride *= sizes[d];
}
return true;
```

- A 1-D or scalar contiguous array is both C and F contiguous. A 2-D+ array is both only if at most one dimension is larger than 1.
- `contiguous()` / `np.ascontiguousarray`: return self if already C-contiguous, else allocate and copy in logical order. [DOC] "contiguous() returns itself if input tensor is already contiguous, otherwise it returns a new contiguous tensor by copying data." (tensor_view page)
- When ops force a copy: (a) reshape that fails the view rule (A3); (b) handing data to a kernel that needs dense memory (BLAS matmul, `.numpy()`-style export of an odd layout, `tolist` does not need it); (c) advanced indexing (A6); (d) NumPy ufuncs on small non-contiguous inputs are copied to get a single inner loop [DOC: "For input arrays that are smaller than the specified buffer size, copies are made of all non-contiguous, misaligned, or out-of-byteorder arrays to ensure that for small arrays, a single loop is used", https://numpy.org/doc/stable/dev/internals.code-explanations.html].
- PyTorch also has memory formats (`channels_last`) and `is_non_overlapping_and_dense`; commonly cut.

### A3. reshape / view

**-1 inference** [SRC `_fix_unknown_dimension`, `numpy/_core/src/multiarray/shape.c`]: at most one negative entry; `known = product of the others`; error if `known == 0` or `size % known != 0`; else `dim = size // known`. Without a -1, require `size == known`.

**When can a reshape be a view?** Group old and new dimensions into runs with equal element counts. Each run of old dimensions that gets merged or re-split must itself be laid out contiguously *within the run*: for consecutive old dims in the run, `strides[i] == shape[i+1] * strides[i+1]`. Runs do not need to be contiguous with each other, and the last stride of a run can be anything (including a step > 1).

- [DOC] `Tensor.view`: "each new view dimension must either be a subspace of an original dimension, or only span across original dimensions d, d+1, ..., d+k that satisfy the following contiguity-like condition that for all i = d, ..., d+k-1: stride[i] = stride[i+1] x size[i+1]." https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html
- [SRC] NumPy `_attempt_nocopy_reshape` (`shape.c`): first drops size-1 old axes; then two cursors `oi..oj` and `ni..nj` grow whichever side has the smaller running product until products match; checks `oldstrides[ok] == olddims[ok+1]*oldstrides[ok+1]` for every adjacent pair inside the old run (C order); then sets `newstrides[nj-1] = oldstrides[oj-1]` and fills backward `newstrides[k-1] = newstrides[k]*newdims[k]`. Trailing new 1s get an arbitrary stride. Returns 0 when "not contiguous enough" and the caller copies.
- [SRC] PyTorch `computeStride_impl` (`aten/src/ATen/TensorUtils.cpp`): same idea walking from the last dim backward. It accumulates `tensor_numel` over a chunk of old dims; a chunk ends at dim 0 or where `oldstride[d-1] != tensor_numel * chunk_base_stride` (and `oldshape[d-1] != 1`). At each chunk end it assigns new strides `view_numel * chunk_base_stride` while `view_numel < tensor_numel`, and fails (`nullopt`) if `view_numel != tensor_numel`.

Python port of the PyTorch algorithm (element strides). [RUN] It agrees with `torch.Tensor.view` (same strides, or both refuse) on 4,000 random permuted and stepped-sliced tensors of up to 4 dims:

```python
def compute_view_strides(old_shape, old_strides, new_shape):
    # returns list of strides, or None if a copy is needed. Assumes same numel > 0.
    if not old_shape: return [1] * len(new_shape)
    new_strides = [0] * len(new_shape)
    v = len(new_shape) - 1
    base = old_strides[-1]; t_numel = 1; v_numel = 1
    for d in range(len(old_shape) - 1, -1, -1):
        t_numel *= old_shape[d]
        if d == 0 or (old_shape[d-1] != 1 and old_strides[d-1] != t_numel * base):
            while v >= 0 and (v_numel < t_numel or new_shape[v] == 1):
                new_strides[v] = v_numel * base
                v_numel *= new_shape[v]; v -= 1
            if v_numel != t_numel: return None
            if d > 0: base = old_strides[d-1]; t_numel = 1; v_numel = 1
    return new_strides if v == -1 else None
```

**view vs reshape.** [DOC] PyTorch `view` raises when incompatible; `reshape` "returns a view if the shapes are compatible, and copies (equivalent to calling contiguous()) otherwise"; "reshape(), reshape_as() and flatten() can return either a view or new tensor, user code shouldn't rely on whether it's view or not." NumPy `reshape` copies silently; `reshape(..., copy=False)` raises "Unable to avoid creating a copy while reshaping." [SRC `_reshape_with_copy_arg`, RUN].

**Worked examples** [RUN, both libraries]. `a = arange(24).reshape(2,3,4)`, element strides `(12,4,1)`.

1. Works on non-contiguous input: `t = a.transpose(0,1)` has shape `(3,2,4)`, strides `(4,12,1)`, not contiguous. `t.view(3,2,2,2)` succeeds with strides `(4,12,2,1)`: only the last dim is split, no dims are merged.
2. Works on a stepped slice: `u = a[:, :, ::2]` has shape `(2,3,2)`, strides `(12,4,2)`, not contiguous. `u.view(6,2)` succeeds with strides `(4,2)`: merging dims 0 and 1 needs `12 == 3*4`, true.
3. Cannot: `t.view(3,8)` fails ("view size is not compatible with input tensor's size and stride") because merging dims 1 and 2 needs `strides[1] == shape[2]*strides[2]`, i.e. `12 == 4*1`, false. `t.reshape(3,8)` copies (data pointer differs). NumPy: `np.shares_memory` is False, and `copy=False` raises.
4. Cannot: `s = a[:, ::2, :]` shape `(2,2,4)` strides `(12,8,1)`; `s.reshape(2,8)` copies (`8 != 4*1`), but `s.reshape(2,2,2,2)` is a view.

### A4. Other view ops (all are metadata edits)

| Op | Offset | Shape | Strides |
|---|---|---|---|
| `permute(p)` / `transpose` / `swapaxes` / `.T` | same | `shape[p[i]]` | `strides[p[i]]` |
| `unsqueeze(d)` / `np.expand_dims` / `None` index | same | insert 1 | insert any value; PyTorch uses `shape[d]*strides[d]` (or 1 at the end) so contiguity is kept |
| `squeeze(d)` | same | drop a size-1 dim | drop that stride |
| `expand` / `broadcast_to` | same | size-1 dim becomes n; new leading dims added | stride **0** for every stretched or added dim |
| int index `x[i]` on dim k | `+= i*strides[k]` | drop dim k | drop |
| slice `start:stop:step` on dim k | `+= start*strides[k]` | `len(range(start, stop, step))` | `strides[k] * step` |
| `flip` on dim k (NumPy only) | `+= (n-1)*strides[k]` | same | `-strides[k]` |
| `diagonal` (2-D) | same (or shifted) | `min(n,m)` | `strides[0]+strides[1]` |
| `unfold(dim,size,step)` / `sliding_window_view` | same | `shape[dim] -> (n-size)//step+1`, append `size` | `strides[dim]*step` on dim, append original `strides[dim]` |
| `as_strided(shape, strides[, offset])` | given | given | given, unchecked |

- [SRC] `inferExpandGeometryImpl` (`aten/src/ATen/ExpandUtils.cpp`): aligns from the right; `-1` keeps a size; a size mismatch is legal only if the existing size is 1, then `stride = 0`. New leading dims get `stride = expandedSizes[i+1]*expandedStrides[i+1]` before being forced to 0 when the size differs from 1.
- [RUN] `np.broadcast_to(np.arange(3.), (4,3)).strides == (0, 8)` and the result is read-only (`flags.writeable == False`). `torch.arange(3.).expand(4,3).stride() == (0, 1)`; an in-place op on it raises "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."
- [RUN] Negative strides: `a[::-1].strides == (-96, 32, 8)` and shares memory in NumPy. PyTorch: `x[::-1]` raises "step must be greater than zero"; [DOC] "torch.flip makes a copy of input's data. This is different from NumPy's np.flip" (https://docs.pytorch.org/docs/2.15/generated/torch.flip.html).
- Slicing: Python's `slice.indices(n)` gives the normalized `(start, stop, step)`; the three formulas above then cover every basic index, including negative steps if strides may be negative.
- [RUN] `torch.arange(6.).unfold(0,3,1).stride() == (1, 1)`; `sliding_window_view(np.arange(6.), 3).strides == (8, 8)`. Overlapping windows: several logical elements alias one memory cell.
- [DOC] `as_strided`: "This function has to be used with extreme care"; it can point at invalid memory; advised `writeable=False`. NumPy 2.5 adds a `check_bounds` argument. https://numpy.org/doc/stable/reference/generated/numpy.lib.stride_tricks.as_strided.html
- [DOC] Full PyTorch view-op list (basic indexing, `as_strided`, `detach`, `diagonal`, `expand`, `movedim`, `narrow`, `permute`, `select`, `squeeze`, `transpose`, `t`, `T`, `unflatten`, `unfold`, `unsqueeze`, `view`, `unbind`, `split`, `chunk`, `swapaxes`, ...): tensor_view page above.

### A5. Broadcasting, elementwise iteration, reductions, dtypes

**Rule.** Align shapes from the right. Missing leading dims count as 1. Per dim, sizes must be equal or one of them is 1; the result takes the other size.

- [SRC] `infer_size_impl` (`ExpandUtils.cpp`): loop `i` from `ndim-1` down; `sizeA = a[dimA] if dimA >= 0 else 1`; error "The size of tensor a (..) must match the size of tensor b (..) at non-singleton dimension i" unless equal or one is 1; `expanded[i] = sizeB if sizeA == 1 else sizeA` ("1s map to the other size (even 0)").
- [DOC] NumPy: https://numpy.org/doc/stable/user/basics.broadcasting.html

**How a binary op iterates.** Broadcasting is not a data copy: each operand is turned into a view with the result shape and stride 0 on stretched dims, then one loop walks all operands in lockstep adding per-operand strides.

- [SRC] PyTorch `TensorIteratorBase::build` (`aten/src/ATen/TensorIterator.cpp`), in order: `compute_mem_overlaps` (outputs must not overlap internally or alias inputs), `compute_shape` (broadcast shape), `compute_types` (common dtype by promotion), `compute_strides` (per-operand strides after broadcasting, 0 on stretched dims, in bytes), `reorder_dimensions` ("Sort the dimensions based on strides in ascending order with reduced dims at the front", so the fastest-moving memory dim becomes the inner loop even for permuted inputs), `allocate_or_resize_outputs`, `coalesce_dimensions` (merge adjacent dims that are contiguous for every operand, so a fully contiguous op becomes one 1-D loop). The header says it "is inspired by NumPy's Array Iterator API (NpyIter)". Kernels are 1-D loops `loop(char** data, const int64_t* strides, int64_t n)`.
- [DOC] NumPy ufuncs wrap "basic 1-D loops"; execution picks one-loop (all operands contiguous/uniform stride, aligned, right dtype), strided-loop (iterate all but the largest dim, call the 1-D inner loop with strides), or buffered-loop (cast/copy chunks no bigger than the buffer size). https://numpy.org/doc/stable/dev/internals.code-explanations.html . Python-level access to the same machinery: `np.nditer` with `external_loop`, `multi_index`, `buffered` flags (https://numpy.org/doc/stable/reference/arrays.nditer.html).

The reference pure-Python form is an odometer:

```python
def binary(f, a, b, out):               # all three already have the result shape (strides may be 0)
    idx = [0] * out.ndim
    pa, pb, po = a.offset, b.offset, out.offset
    for _ in range(out.size):
        out.buf[po] = f(a.buf[pa], b.buf[pb])
        for d in range(out.ndim - 1, -1, -1):      # increment with carry
            idx[d] += 1; pa += a.strides[d]; pb += b.strides[d]; po += out.strides[d]
            if idx[d] < out.shape[d]: break
            pa -= a.strides[d] * out.shape[d]; pb -= b.strides[d] * out.shape[d]
            po -= out.strides[d] * out.shape[d]; idx[d] = 0
```

**Reductions with axis/keepdim.** [SRC] PyTorch `make_reduction` + `review_reduce_result` (`aten/src/ATen/native/ReduceOpsUtils.h`): allocate the result with the reduced shape, then view it with the *input's* shape by inserting the reduced dims with size 1 and **stride 0** (`result.as_strided(shape, stride)`), and run the same TensorIterator with the output marked read-write. Every input element accumulates into the one output cell its index maps to. So a reduction is a broadcast run in reverse: output has stride 0 on reduced dims. `keepdim=False` is `keepdim=True` followed by squeezing those dims. `mean = sum / count`; `max` also needs argmax indices for its gradient.

NumPy reductions are `ufunc.reduce` with `axis`, `keepdims`, `initial`, `where`; `np.add.reduce` uses pairwise summation on contiguous inner loops (UNVERIFIED today; from memory), so float sums can differ in the last bits from a naive left-to-right loop. A judge comparing a learner's sum to NumPy needs a tolerance, not bit equality.

**Dtype promotion basics** [RUN]:

- NumPy 2 (NEP 50): Python scalars are "weak": `np.float32(1) + 3.0 -> float32`; `np.arange(3) + 1.5 -> float64`; `int32 array + np.float32 -> float64` (float32 cannot hold all int32).
- PyTorch: category wins (bool < int < float < complex), then size within the category among tensors of that category: `int32 tensor + float32 tensor -> float32`.
- True division of ints gives the default float: NumPy float64, PyTorch float32.
- Integer sums: `np.int32 array.sum()` is int64 on 64-bit platforms.
- Default float: NumPy float64, PyTorch float32.

Commonly cut: full dtype lattice, casting rules, buffered casting. A float-only library (float64 default, optional float32, plus int64 index tensors and bool masks) keeps the mechanism and drops the bookkeeping.

### A6. Advanced indexing, gather/scatter, setitem, aliasing

- [DOC] "Advanced indexing always returns a copy of the data (contrast with basic slicing that returns a view)." https://numpy.org/doc/stable/user/basics.indexing.html . Why: the selected elements have no constant per-dimension step, so no `(offset, strides)` pair can describe them. PyTorch follows NumPy here [DOC tensor_view note].
- Result shape with index arrays: the index arrays broadcast against each other; that broadcast shape replaces the indexed dims. If the advanced indices are all adjacent the new dims go in place; if separated by a slice they go first (NumPy rule; [DOC] same page). A boolean mask of k dims is equivalent to `nonzero()` giving k integer index arrays.
- `__setitem__` with any index writes into the existing buffer: basic index = make the view, then copy/broadcast the value into it (needle calls this `EwiseSetitem`/`ScalarSetitem`); advanced index = scatter. [DOC] "Assignment via either basic or advanced indexing is in-place."
- Repeated indices: `x[[0,0,1]] += 1` adds once per distinct index (it is get, add, set with last-write-wins); `np.add.at(x, [0,0,1], 1)` accumulates. [RUN] gives `[1 2 2 3 4]` then `[3 3 2 3 4]`. PyTorch equivalents: `index_put_(accumulate=True)`, `index_add_`, `scatter_add_`.
- Semantics:
  - `gather(x, dim, idx)`: `out[i][j][k] = x[idx[i][j][k]][j][k]` for `dim=0`; `out.shape == idx.shape`.
  - `scatter_(dim, idx, src)`: `self[idx[i][j][k]][j][k] = src[i][j][k]`; with duplicates the result is nondeterministic unless a `reduce`/`scatter_add_` is used.
  - `index_add_(dim, index, src)`: `self[index[i], ...] += src[i, ...]`, accumulating over duplicates.
  - `index_select(dim, index)`: copy of whole slices along `dim`.
- Aliasing hazards:
  - [RUN] `z = np.arange(5); z[1:] += z[:-1]` gives `[0 1 3 5 7]`: NumPy detects input/output overlap and behaves as if no overlap. [DOC] "Operations where ufunc input and output operands have memory overlap are defined to be the same as for equivalent operations where there is no memory overlap. Operations affected make temporary copies as needed" (https://numpy.org/doc/stable/reference/ufuncs.html). A naive from-scratch loop gives the running-sum answer `[0 1 3 6 10]` instead; this is a good bug to plant.
  - Writing through a stride-0 (expanded) or overlapping (`unfold`, `as_strided`) view: NumPy marks `broadcast_to` results read-only; PyTorch raises at op time (A4).
  - Writing into a view changes the base and every other view [DOC, RUN].

### A7. matmul

- [DOC] `torch.matmul`: 1-D x 1-D dot; 2-D x 2-D matrix product; a 1-D operand gets a 1 prepended (left) or appended (right) and removed afterward; for N-D, "The first N-2 dimensions of each argument, the batch dimensions, are broadcast... The last 2, the matrix dimensions, are handled as in the matrix-matrix product." Example: `(j,1,n,m) @ (k,m,p) -> (j,k,n,p)`. https://docs.pytorch.org/docs/2.15/generated/torch.matmul.html . `np.matmul` has the same rule.
- [SRC] `_matmul_impl` (`aten/src/ATen/native/LinearAlgebra.cpp`): dispatches 1-D/2-D cases to `dot`/`mv`/`mm`; when one side is <= 2-D it folds the batch into rows and calls one `mm`; otherwise `infer_size` on the batch shapes, `expand` both operands to `batch + (n,m)` / `batch + (m,p)`, `reshape` to `(prod(batch), n, m)` and `(prod(batch), m, p)`, call `bmm`, then view the result as `batch + (n,p)`. So batched matmul is expand (stride 0) + reshape (which copies an expanded operand) + a 3-D kernel.
- Pure Python cost [RUN, CPython 3.15, M1 Max]: 64x64 @ 64x64 takes about 10 ms (zip/sum or triple loop), 128x128 about 80 ms, versus 3 and 15 microseconds in NumPy. About 35 ns per multiply-add. Reasonable in pure Python: correctness tests up to a few thousand multiply-adds, a 2-layer MLP on toy data. Not reasonable: training a batched RNN (see E1).
- Commonly cut: BLAS, blocking/tiling, SIMD. needle hw3 includes `MatmulTiled`/`AlignedDot` in C++ as its nod to this.

### A8. Printing, `tolist`, `item`

- `item()`: only for one-element tensors; read `buf[offset]` (plus zero index on every dim).
- `tolist()`: recursion over dims; at depth d, for `i in range(shape[d])` recurse with `offset + i*strides[d]`. Works on any view without compaction, which makes it the natural first test oracle for every view op.
- `x[i, j, k]` with all ints: `buf[offset + i*s0 + j*s1 + k*s2]` with negative-index wraparound and bounds checks.
- Printing: recursion like `tolist` plus formatting (common width, precision, summarization with `...` beyond a threshold). Faithful libraries implement the recursion; the summarization and alignment rules are commonly cut.

### What to include and what to cut

Must include (these are the mechanism): separate storage; offset/shape/strides; element access; `tolist`; contiguity test and `contiguous()`; permute/transpose; basic indexing with ints, slices, steps, `None`, `...`; squeeze/unsqueeze; expand with stride 0; reshape with the real view rule and copy fallback (`view` raises, `reshape` copies); broadcasting shape rule; strided elementwise iteration for unary/binary ops; reductions with axis/keepdim via the stride-0 output trick; `__setitem__` through views; integer-array and boolean-mask getitem (copy) and an accumulating scatter (`index_add`), because autodiff of `getitem` needs it; matmul including the batched expand/reshape/3-D-kernel path; base tracking; a version counter (one integer on the storage, bumped on every in-place write) because Part 3 needs it.

Worth one lesson each as stretch: negative strides/flip as a view (NumPy) vs copy (PyTorch); `unfold`/sliding windows; `as_strided` and overlap hazards; dimension reordering and coalescing for speed; overlap detection for in-place ops.

Commonly cut, with reasons: full dtype system and casting (bookkeeping, little insight); F-order and memory formats (mirror image of C order); complex, object, structured dtypes; byte order and alignment; devices; BLAS/SIMD; `nditer` buffering; print summarization; `resize`; sparse layouts. MiniTorch [SRC `minitorch/tensor_data.py`] has no offset field (`TensorData` is storage, shape, strides), no slicing (get/set by full multi-index only), a looser contiguity test ("outer dimensions have bigger strides than inner dimensions"), no reshape view rule (its `view` requires contiguous; from memory), and no advanced indexing. needle [SRC hw3 `ndarray.py`, notebook] has offset and slicing with steps, but cuts dim-dropping indexing ("`__getitem__()` call, unlike numpy, will never change the number of dimensions"), reshape of non-compact arrays (`reshape` raises "if the matrix is not compact"), and advanced indexing.

---

## B. How real reverse-mode engines work

### B1. PyTorch autograd (2.15)

Sources: autograd mechanics note https://docs.pytorch.org/docs/2.15/notes/autograd.html ; extending note https://docs.pytorch.org/docs/2.15/notes/extending.html ; `torch/csrc/autograd/{engine.cpp, engine.h, node.h, input_metadata.cpp, functions/accumulate_grad.h, FunctionsManual.cpp}`; `tools/autograd/derivatives.yaml`.

**Graph.** [DOC] "autograd records a graph recording all of the operations that created the data as you execute operations, giving you a directed acyclic graph whose leaves are the input tensors and roots are the output tensors... Internally, autograd represents this graph as a graph of Function objects... the `.grad_fn` attribute of each torch.Tensor is an entry point into this graph." "The graph is recreated from scratch at every iteration."

- A `Node` (`grad_fn`) is the *backward* function of one forward op. It holds `next_edges`: one `Edge(function, input_nr)` per forward input, pointing at the node that produced that input and which of that node's inputs to feed. [SRC `node.h`]
- A tensor holds `(grad_fn, output_nr)`. A leaf that requires grad has no `grad_fn`; edges to it point at an `AccumulateGrad` node. [SRC `node.h`: "`AccumulateGrad` function is a *sink*: it takes one input, but produces no outputs, instead accumulating the input as a side effect. At the other extreme, the `GraphRoot` function receives no inputs from other functions, but produces multiple outputs."]
- [RUN] `(x * w).grad_fn.next_functions == ((AccumulateGrad, 0), (AccumulateGrad, 0))`.
- Nodes save what their formula needs (inputs and/or outputs) as `SavedVariable`s, each with the version counter value at save time. [DOC "Saved tensors": e.g. `x.pow(2)` saves `x`; `exp` saves its result.]

**requires_grad, leaf, non-leaf.** [DOC] `requires_grad` defaults to false; an op's output requires grad if any input does; "only leaf tensors with `requires_grad=True` will have gradients accumulated into their `.grad` fields"; non-leaf tensors (those with a `grad_fn`) "will automatically have `requires_grad=True`". Non-leaf `.grad` is kept only after `retain_grad()` [RUN]. In-place ops on a leaf that requires grad raise "a leaf Variable that requires grad is being used in an in-place operation" [RUN].

**How `backward()` orders work.** Not a plain reversed topological list. [SRC `engine.cpp`]

1. `compute_dependencies(graph_root, task, min_topo_nr)`: an iterative traversal from the root over `next_edges` that does `dependencies[next] += 1` for every edge, i.e. counts, for each node, how many gradient contributions it will receive. `topological_nr` (longest path to a leaf) is used only to prune parts of the graph that cannot reach the requested inputs.
2. A `ReadyQueue` per device, a `std::priority_queue` ordered by `sequence_nr` (a per-thread counter that increases as nodes are created), so among ready nodes the most recently created runs first [SRC `engine.h` `CompareNodeTaskTime`, `node.h` class comment].
3. Worker loop: pop a `NodeTask(fn, InputBuffer)`, call the node's `apply` on the buffered gradients, run `validate_outputs`, then for each output edge: `--dependencies[next]`; add the gradient into `not_ready[next]`'s `InputBuffer` at slot `input_nr` (`InputBuffer::add` sums when a slot is already filled); when the count hits zero move `next` to the ready queue. [SRC `Engine::evaluate_function`]

So a node runs only after every consumer has delivered its contribution. Gradient accumulation at fan-out happens in the `InputBuffer`, before the node runs. [SRC `node.h`: "When two or more Edges (from different sources) point at the same input to a Node, the values produced along all of these edges are implicitly summed prior to being forwarded to the target Node."] A comment in `engine.cpp` says why counts are still needed alongside sequence numbers: "We need count dependencies even though we have sequence_nr, because in the accumulate_grad case we cannot assume the outputs to have higher sequence_nr than the inputs".

A reversed DFS post-order (micrograd, needle, MiniTorch) gives the same gradients; the dependency-count form is Kahn's algorithm with a priority tie-break, needs no recursion, and matches the real engine.

**Leaf accumulation.** [SRC `accumulate_grad.h`] If `.grad` is undefined: steal the incoming tensor when no one else references it and grad mode is off, else clone. If defined and grad mode is off: `variable_grad += new_grad` in place. If grad mode is on (`create_graph=True`): `variable_grad = variable_grad + new_grad` out of place so the sum is itself differentiable. Hence `.grad` accumulates across `backward()` calls until zeroed [DOC `Tensor.backward`: "This function accumulates gradients in the leaves - you might need to zero .grad attributes or set them to None before calling it"; RUN].

**Un-broadcasting is done by the engine, not by each formula.** [SRC] `derivatives.yaml` has `add.Tensor: self: grad, other: grad` and `mul.Tensor: self: grad * other` with no shape fix. After every node runs, `validate_outputs_impl` (`engine.cpp`) calls `metadata.maybe_reduce(i, grad, ...)` (`input_metadata.cpp`): if the produced gradient's shape differs from the recorded shape of the forward input but is expandable from it, it calls `reduce_grad`, which is `at::sum_to(grad, input_shape)`. [SRC `_sum_to`, `aten/src/ATen/ExpandUtils.h`]:

```cpp
leading_dims = grad.dim() - shape.size();
reduce_dims = [0 .. leading_dims) + [i for i >= leading_dims if shape[i-leading_dims] == 1 and grad.size(i) != 1];
if (!reduce_dims.empty()) tensor = tensor.sum(reduce_dims, /*keepdim=*/true);
return leading_dims > 0 ? tensor.view(shape) : tensor;
```

`Tensor.sum_to_size` exposes it [RUN: `torch.ones(2,3).sum_to_size(1,3) == [[2,2,2]]`]. `expand`'s own backward is also `at::sum_to(grad, self.sizes())`.

**retain_graph.** [DOC "Graph retaining"; SRC `if (!graph_task->keep_graph_) fn.release_variables();`] After a node runs its saved tensors are freed unless `retain_graph=True`; a second backward raises "Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)" [RUN].

**create_graph (higher order).** Backward formulas are written with ordinary differentiable tensor ops. With `create_graph=True` grad mode stays on during the backward pass, so those ops record a new graph and the returned gradient has a `grad_fn` [RUN: `grad(a**3, a, create_graph=True)` then `grad` again gives 12 at a=2]. `derivatives.yaml` therefore also has entries for the backward helpers themselves, e.g. `tanh_backward(grad_output, output)` has its own derivative lines. This is the same idea as needle's "backward builds graph nodes", applied lazily.

**no_grad, detach.** [DOC "Locally disabling gradient computation"] `no_grad` makes every op behave as if no input required grad: outputs have `requires_grad=False`, no node is created [RUN]. `detach()` returns a view of the same storage with no `grad_fn`; it shares the version counter, so an in-place write through the detached tensor is still caught [RUN: version goes 0 -> 1 and the later backward raises]. Inference mode additionally drops version counting (cut).

**In-place and version counters.** [DOC] "Every tensor keeps a version counter, that is incremented every time it is marked dirty in any operation. When a Function saves any tensors for backward, a version counter of their containing Tensor is saved as well. Once you access `self.saved_tensors` it is checked, and if it is greater than the saved value an error is raised." [RUN] `y = w.exp(); y.add_(1); y.sum().backward()` raises "one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [3]], which is output 0 of Exp, is at version 1; expected version 0 instead." Views share the base's counter [RUN: writing `v[0,0]=9` bumps both].

**Views + in-place.** [DOC] "Every in-place operation requires the implementation to rewrite the computational graph." [RUN] after `v = base[:2]; v.mul_(2)`, `base.grad_fn` is `CopySlices` and `v.grad_fn` is regenerated (`AsStridedBackward0`): the base's history is rewritten to "old base with the slice replaced by the new values". This is the hardest part of the real engine. Commonly cut: every teaching engine either bans in-place on tracked tensors or only checks the version counter.

**Hooks.** [DOC "Backward Hooks execution"] `Tensor.register_hook(fn)` runs when the gradient for that tensor is computed and may return a replacement gradient [RUN: hook `g*10` scales the upstream leaf grad]; `retain_grad` is implemented as a hook; order per node: tensor hooks, node pre-hooks, `.grad` update for retained tensors, node runs, post-accumulate hooks, node post-hooks.

**Custom Function.** [DOC extending note] `torch.autograd.Function` subclass with `@staticmethod forward(ctx, *inputs)` and `backward(ctx, *grad_outputs)`; `ctx.save_for_backward(...)` for tensors (so version checks and double backward work), `ctx.mark_non_differentiable`, `ctx.mark_dirty` for in-place, `ctx.set_materialize_grads(False)`, `@once_differentiable`; test with `gradcheck` and `gradgradcheck`. [RUN] a custom `Exp` passes `gradcheck`.

**Non-differentiable points.** [DOC] rules in order: use the gradient if it exists; else for locally convex functions "use a subgradient of minimum norm"; concave: supergradient of minimum norm; else by continuity. [RUN] `relu'(0) = 0`; `x.max()` splits evenly over ties (`[0, .5, .5]`); `x.amax(dim)` splits evenly; `x.max(dim)` (which returns indices) sends everything to the one returned index.

**Forward mode.** `torch.autograd.forward_ad` dual tensors [RUN]; `derivatives.yaml` `result:` lines are the JVP formulas next to the VJP lines.

A faithful teaching engine includes: Node objects separate from tensors, edges with input slots, an accumulate-at-leaf sink, dependency counting with a ready queue (or at minimum an iterative topological order), summing at fan-out before a node runs, `requires_grad` propagation, leaf/non-leaf and `retain_grad`, `no_grad`, `detach`, saved tensors with version checks, graph freeing and `retain_graph`, a central `sum_to` un-broadcast, a custom-Function API, and backward formulas written in differentiable tensor ops so `create_graph` works. Commonly cut: CopySlices view rewriting, multithreading and device queues, reentrant backward, anomaly mode, complex numbers, sparse grads, hooks on nodes.

### B2. Other designs

**Tape / tracing (HIPS autograd, "autodidact").** [SRC `mattjj/autodidact` `autograd/core.py`, `tracer.py`] NumPy functions are wrapped by `primitive`; calling one on a boxed value unboxes, runs real NumPy, and records a `Node(value, fun, args, kwargs, parent_argnums, parents)`. `make_vjp(fun, x)` traces once; `backward_pass` walks `toposort(end_node)` with an `outgrads` dict, looks up `primitive_vjps[fun][argnum]` and calls `vjp(outgrad, value, *args)`. VJPs are registered separately from the ops with `defvjp`. Teaches: a clean split between tracing, the VJP table, and the graph walk; `grad` as a function transform; un-broadcast as a helper (`unbroadcast`) inside each VJP. Hides: the array library (it is NumPy), in-place and views (unsupported), stateful `.grad`. HIPS/autograd is still maintained (last push 2026-11-28) and describes itself as supporting reverse and forward mode that "can be composed arbitrarily".

**Closure per node (micrograd).** [SRC `karpathy/micrograd` `engine.py`] Each `Value` stores `data`, `grad`, `_prev`, and a `_backward` closure created in the op that does `self.grad += local * out.grad`. `backward()` builds a recursive DFS post-order, sets `self.grad = 1`, and calls closures in reverse. Teaches: the chain rule and fan-out `+=` in about 100 lines. Hides: everything tensor-shaped (broadcasting, reductions, views), the tensor/node split, graph freeing, higher order (closures do raw float math), and recursion limits on deep graphs. Karpathy's 2026 "microgpt" (released 2026-02-12, about 200 lines of pure Python) trains a GPT on the names dataset with the same scalar engine (secondary sources; gist not re-read, UNVERIFIED).

**Backward as graph ops (CMU needle).** [SRC `dlsyscourse/hw1` `python/needle/autograd.py`, hw1 notebook] Each `Op` has `compute` (raw arrays) and `gradient(out_grad, node)` which must be written "using only needle operations... so that we can construct the gradients themselves via a computation graph". `compute_gradient_of_variables` walks `reversed(find_topo_sort([output]))` keeping `node_to_output_grads_list` and summing partial adjoints. The notebook: this "will therefore give us higher-order differentiation 'for free'". Teaches: reverse mode as graph extension, the op/tensor split, explicit `BroadcastTo`/`Summation`/`Reshape`/`Transpose` gradients (no implicit broadcasting, so the learner writes every shape fix). Hides: views/in-place in autograd, eager memory freeing (the graph and every intermediate stay alive until tensors are detached; `autograd.py` has `detach` and a `LAZY_MODE` flag; that this is a common memory problem for students is from memory, UNVERIFIED), dependency-count scheduling.

**Function transforms (JAX Autodidax).** [DOC https://docs.jax.dev/en/latest/autodidax.html] Part 1: primitives dispatch to the top interpreter on a stack (`MainTrace`, `Trace`, `Tracer`); eval, `jvp`, and `vmap` are interpreters. Part 2: trace to a `jaxpr` IR. Part 3: `jit` via XLA. Part 4: reverse mode is `linearize` (partial evaluation of the JVP to get the linear tangent program) followed by transposition of that linear jaxpr (`eval_jaxpr_transposed`); `grad` wraps `vjp`. Part 5: `cond`. Uses NumPy for evaluation. Teaches: forward mode first, reverse mode as transpose of linearized forward mode, composable transforms, IR. Hides: mutation, views, and the dynamic tape; it is long (the page is over 100k characters) and hard going without the JAX mental model.

**Lazy graph + compiler (tinygrad).** [SRC `tinygrad/tinygrad` `tensor.py`, `mixin/gradient.py`, README] A `Tensor` wraps a `UOp` expression graph; nothing runs until `realize`. `Tensor.backward` does `self.uop.toposort()` and calls `self.gradient(...)`; gradients are produced by a `PatternMatcher` (`pm_gradient`) with one rule per primitive op that returns new UOps, e.g. `(UPat(Ops.RECIP), lambda ctx, ret: (-ctx * ret * ret,))`, and reductions via `reduce_gradient` (`ADD` -> broadcast back; `MAX` -> tie mask divided by tie count). The README describes "IR-based autodiff over primitives (like JAXPR + XLA)". Movement ops (reshape, permute, expand, pad, shrink, flip) are IR nodes, not stride edits on a buffer. Teaches: a small primitive set, AD as graph rewriting, laziness and fusion. Hides: strided memory (the compiler decides layout), eager semantics. `teenygrad` (an eager cut-down) was last pushed 2024-03-09 and is stale.

### B3. Vector-Jacobian products for a tensor engine

Notation: `g` is the gradient arriving for the output; `unb(t, shape)` is `sum_to` from B1. If the engine applies `sum_to` centrally (PyTorch), the per-op formulas can omit `unb`. PyTorch formulas are from `derivatives.yaml` / `FunctionsManual.cpp` [SRC] unless marked.

| Op (forward) | VJP | Classic mistake |
|---|---|---|
| `z = x + y` | `gx = unb(g, x.shape)`, `gy = unb(g, y.shape)` | No un-broadcast, so a bias of shape `(H,)` gets a grad of shape `(B,H)`. Summing a size-1 dim without `keepdim` and losing the dim. |
| `z = x - y`, `z = -x` | `gx = g`, `gy = -g` (then `unb`) | Sign on `y`. |
| `z = x * y` | `gx = unb(g * y)`, `gy = unb(g * x)` | Using output instead of the other input; no `unb`; `x * x` written as one input used twice must accumulate both contributions. |
| `z = x / y` | `gx = unb(g / y)`, `gy = unb(-g * x / y**2)` (PyTorch: `-grad * ((self / other) / other)`) | Sign; `y**2` overflow; masking after dividing by zero still gives NaN grads [DOC "Division by Zero in Autograd"]. |
| `z = x ** c` (scalar c) | `gx = g * c * x**(c-1)` | `c = 0` gives `0 * x**-1` = NaN at `x = 0`; PyTorch guards with `where(exponent == 0, 0, ...)`. |
| `z = x ** y` | `gx = g * y * x**(y-1)`, `gy = g * z * log(x)` | `log(0)` at `x = 0`: PyTorch returns 0 there when `y >= 0`. |
| `Z = X @ Y` (2-D) | `gX = g @ Y.T`, `gY = X.T @ g` (PyTorch `mm`: `grad.mm(mat2.t())`, `self.t().mm(grad)`) | Transposing the wrong factor or wrong order. |
| batched matmul | `gX = unb(g @ Y.mT, X.shape)`, `gY = unb(X.mT @ g, Y.shape)` where `.mT` swaps the last two dims | Using `.T` (reverses all dims); forgetting to sum over broadcast batch dims; 1-D operands need the unsqueeze/squeeze the forward did. [RUN] `A(5,1,2,3) @ B(4,3,6)`: grads come back with the input shapes. In torch 2.15 CPU the `grad_fn` is `UnsafeViewBackward0`: matmul is differentiated through its expand/reshape/bmm decomposition. |
| `s = x.sum(axis, keepdim)` | `gx = expand(g with reduced dims re-inserted as 1, x.shape)` (PyTorch `sum_backward`: `unsqueeze_multiple(grad, dims, ndim).expand(sizes)`) | With `keepdim=False`, expanding `g` without re-inserting the dims: wrong axis alignment, or a silent wrong answer when sizes happen to match. |
| `m = x.mean(axis)` | `sum` rule divided by the count of reduced elements | Dividing by `x.size` instead of the product of the reduced dims. |
| `m = x.max(axis)` (values) | `gx = mask * g_expanded`, `mask = (x == m_expanded)`; ties: either split `g / mask.sum(axis, keepdim)` (PyTorch `amax`: `scale_grad_by_count`) or route to the one argmax index (PyTorch `max(dim)`) | Unsplit mask on ties multiplies the gradient by the tie count; finite differences disagree at ties in any case. |
| `y = x.reshape(s)` / `view` | `gx = g.reshape(x.shape)` | Trying to "undo" with the wrong order. |
| `y = x.permute(p)` | `gx = g.permute(argsort(p))` (PyTorch `permute_backwards` builds the inverse permutation) | Applying `p` again; correct only when `p` is an involution, so 2-D transpose tests pass and 3-D permutes fail. |
| `y = x.expand(s)` / `broadcast_to` | `gx = unb(g, x.shape)` (PyTorch: `at::sum_to(grad, self.sizes())`) | Slicing or reshaping `g` instead of summing. |
| `y = x[basic index]` | `gx = zeros(x.shape); gx[index] = g` (PyTorch `slice_backward`, `select_backward`: zero-pad) | `+=` vs `=` does not matter here (no overlap); allocating `gx` per call is wasteful but correct. |
| `y = x[int arrays / mask]` | `gx = zeros(x.shape); index_add / np.add.at(gx, index, g)` (PyTorch: `index_put(zeros, indices, grad, accumulate=True)`) | Plain `gx[idx] = g` or `gx[idx] += g` drops contributions for repeated indices. [RUN] `a[[0,0,2]].sum()` gives grad `[2,0,1,0]`. This is the embedding-lookup gradient. |
| `gather(x, dim, idx)` | `gx = zeros.scatter_add(dim, idx, g)` | Same repeated-index problem. |
| `cat(xs, dim)` | split `g` along `dim` at the input sizes | Off-by-one offsets; assuming equal sizes. |
| `stack(xs, dim)` | `g.select(dim, i)` for input i (unbind) | Confusing with `cat` (stack adds a dim). |
| `y = exp(x)` | `gx = g * y` | Recomputing `exp(x)` is fine; saving `x` and modifying it in place is the bug the version counter catches. |
| `y = log(x)` | `gx = g / x` | `x = 0`. |
| `y = tanh(x)` | `gx = g * (1 - y**2)` | Using `x` in place of `y`. |
| `y = sigmoid(x)` | `gx = g * y * (1 - y)` | Unstable forward for large negative `x` if written `1/(1+exp(-x))` without care. |
| `y = relu(x)` | `gx = g * (x > 0)` (PyTorch `threshold_backward(grad, result, 0)`; derivative 0 at 0) | `>=` vs `>` only matters at exactly 0 but breaks grad checks at planted zeros. |
| `y = logsumexp(x, axis)` | `gx = g_expanded * exp(x - y_expanded)` = `g * softmax(x)` (PyTorch `logsumexp_backward`) | Forward without subtracting the max overflows; forgetting to re-insert the reduced dim. |
| `y = log_softmax(x, axis)` | `gx = g - exp(y) * g.sum(axis, keepdim=True)` (PyTorch `_log_softmax_backward_data`) | Dropping the second term. |
| cross-entropy, mean over N, from logits | `g_logits = (softmax(logits) - onehot(target)) / N` | Missing `1/N`; computing `log(softmax)` in two steps and getting `log(0)`. |
| `y = where(c, a, b)` | `ga = unb(where(c, g, 0))`, `gb = unb(where(c, 0, g))`; `c` non-differentiable | Gradient "leaks" through `c`; NaN from the unselected branch still propagates if that branch computed a NaN/inf. |
| `masked_fill(x, m, v)` | `gx = g.masked_fill(m, 0)` | Forgetting to zero. |
| `maximum(a, b)` | PyTorch splits `g/2` on ties, else routes to the larger | Double counting on ties. |

### B4. Gradient checking

- Central difference: `(f(x + h e_i) - f(x - h e_i)) / (2h)`, error O(h^2) plus rounding error about `eps_machine * |f| / h`.
- [RUN] vanilla tanh RNN + softmax loss, H=16, T=12, max relative error of dL/dWhh vs central difference:

| h | 1e-1 | 1e-2 | 1e-3 | 1e-4 | 1e-5 | 1e-6 | 1e-7 | 1e-8 |
|---|---|---|---|---|---|---|---|---|
| float64 | 1.2e-2 | 1.2e-4 | 1.2e-6 | 1.2e-8 | 1.5e-10 | 1.2e-9 | 1.3e-8 | 1.5e-7 |
| float32 | 1.2e-2 | 9.1e-5 | 8.9e-4 | 7.7e-3 | 7.1e-2 | 0.7 | 1.1 | 1.0 |

  float64: best near h = 1e-5 to 1e-6, and a pass threshold of 1e-6 relative has two orders of margin. float32: best near h = 1e-2 and never better than about 1e-4, so float32 grad checks need h around 1e-2 to 1e-3 and a tolerance around 1e-2, which lets real bugs through. Run grad checks in float64.
- [DOC] `torch.autograd.gradcheck(func, inputs, *, eps=1e-06, atol=1e-05, rtol=0.001, ...)`, compares with `allclose`; "The default values are designed for input of double precision. This check will likely fail if input is of less precision, e.g., FloatTensor"; may fail at non-differentiable points. https://docs.pytorch.org/docs/2.15/generated/torch.autograd.gradcheck.gradcheck.html
- [DOC] CS231n notes: centered formula; relative error `|fa - fn| / max(|fa|, |fn|)`; > 1e-2 probably wrong, < 1e-4 fine for kinked objectives, 1e-7 or less good; use double precision; h around 1e-5; few datapoints; turn off regularization/dropout or fix seeds; watch kinks; check after a short burn-in. https://cs231n.github.io/neural-networks-3/
- How courses grade autodiff:
  - needle [SRC `tests/hw1/test_autograd_hw.py` `gradient_check`]: `eps = 1e-4`, central difference of `f(...).sum()` per element, pass if the summed L2 norm of (analytic - numeric) is below `tol = 1e-6` (inputs are float64 NumPy); plus fixed-value forward tests and remote "mugrade" cases.
  - MiniTorch: `central_difference(f, *vals, arg, epsilon=1e-6)` written by the student in task 1.1, then Hypothesis property tests compare every op's derivative to it on random inputs.
  - makemore part 4 [SRC notebook]: compare each manual `d<var>` to PyTorch's `.grad` with `cmp` (exact equality, `allclose`, max abs diff).
  - CS231n: `eval_numerical_gradient_array` and `rel_error`, expected errors around 1e-8 or less (secondary sources for the exact thresholds, UNVERIFIED).
  - PyTorch itself: `gradcheck` and `gradgradcheck` on every op in float64.
- For this app: check each VJP against central differences in float64 with h = 1e-6 and a mixed tolerance (`atol=1e-6, rtol=1e-4` is comfortable); also compare against `torch.autograd` in float64 as a second oracle; avoid planted inputs at kinks (ReLU at 0, max ties) except in dedicated tests that pin the convention.

### B5. Forward mode

Dual numbers carry `(primal, tangent)`; each op has a JVP rule `t_out = J . t_in`. One pass gives one directional derivative, so a gradient of a scalar loss over n parameters costs n passes; reverse mode costs one. What a lesson adds: (a) JVP rules are the easy direction and make clear that a VJP is the transpose of the same linear map (the `result:` and `self:` lines sit side by side in `derivatives.yaml`); (b) no graph, no tape, constant memory; (c) Hessian-vector products as forward-over-reverse; (d) it is the entry point to the JAX view (Autodidax builds reverse mode from it). Worth one compact lesson near the end (dual tensor wrapper over 5 or 6 ops, check `jvp(f, x, v) == grad(f)(x) . v`), not a core thread.

---

## C. RNN with manual backprop

### C1. Existing treatments

**min-char-rnn** [SRC gist https://gist.github.com/karpathy/d4dee566867f8291f086 , Python 2 NumPy, about 110 lines]. Order of the file: read text and build `char_to_ix`; hyperparameters `hidden_size=100, seq_length=25, learning_rate=1e-1`; parameters `Wxh, Whh, Why ~ N(0,1)*0.01`, zero biases; `lossFun(inputs, targets, hprev)`: forward loop storing `xs, hs, ys, ps` per step with one-hot column vectors, `hs[t] = tanh(Wxh xs[t] + Whh hs[t-1] + bh)`, softmax, summed loss; backward loop from last step: `dy = ps[t]; dy[target] -= 1`, `dWhy += dy hs[t]^T`, `dh = Why^T dy + dhnext`, `dhraw = (1 - hs[t]^2) * dh`, `dWxh += dhraw xs[t]^T`, `dWhh += dhraw hs[t-1]^T`, `dhnext = Whh^T dhraw`; elementwise clip to [-5, 5]; returns last hidden state. `sample(h, seed_ix, n)`. Training loop: sweep the text in chunks of 25, reset `hprev` to zero only at wraparound (so state is carried across chunks while gradients are truncated), sample every 100 iterations, `smooth_loss = 0.999*smooth + 0.001*loss` starting from `-log(1/V)*seq_length`, Adagrad update `mem += g*g; p -= lr*g/sqrt(mem + 1e-8)`. Batch size 1, no gradient check in the file (a comment thread on the gist adds one).

**makemore part 4, "becoming a backprop ninja"** [SRC notebook `nn-zero-to-hero/lectures/makemore/makemore_part4_backprop.ipynb`; README]. Not an RNN: a 2-layer MLP char model with BatchNorm, in PyTorch with autograd as the oracle. Setup: non-standard init so zeros do not hide bugs; forward pass "chunkated" into about 20 one-op lines; `retain_grad()` on every intermediate; `cmp(name, manual, tensor)`.
- Exercise 1: backprop through every intermediate one by one: `dlogprobs` (index assignment `-1/n`), `dprobs`, `dcounts_sum_inv` (sum over the broadcast dim), `dcounts`, `dnorm_logits`, `dlogit_maxes`, `dlogits` (two paths, the max routes via one-hot), `dh`, `dW2`, `db2`, `dhpreact`, the BatchNorm chain (`dbngain`, `dbnraw`, `dbnvar_inv`, `dbnvar`, `dbndiff2`, `dbndiff` with two contributions, `dbnmeani`, `dhprebn`), `dembcat`, `dW1`, `db1`, `demb` (view back), `dC` (loop with `+=` over repeated rows).
- Exercise 2: cross-entropy backward in one line: `softmax(logits); dlogits[range(n), Yb] -= 1; dlogits /= n`.
- Exercise 3: BatchNorm backward in one closed-form expression.
- Exercise 4: train the MLP with the manual backward under `torch.no_grad()`.
What transfers: the staged one-op-per-line forward, an oracle for every intermediate, then the collapsed formulas, then training.

**CS231n.** [DOC https://cs231n.github.io/] Spring 2026: Assignment 2 Q5 is "Image Captioning with Vanilla RNNs" (`RNN_Captioning_pytorch.ipynb`). The classic NumPy version has students write `rnn_step_forward`, `rnn_step_backward`, `rnn_forward`, `rnn_backward`, `word_embedding_forward/backward`, temporal affine and temporal softmax loss in `rnn_layers.py`, each checked with `eval_numerical_gradient_array` (secondary sources). UNVERIFIED whether the 2026 PyTorch-named notebook still asks for manual backward functions.

**CMU 11-785 HW3P1** ("RNNs and GRUs and Search, Oh My!"): NumPy `mytorch` RNN cell forward/backward, BPTT for a multi-layer RNN classifier, GRU cell forward/backward (the long derivation is the known pain point), CTC loss and greedy/beam search; local autograder plus Autolab (from older writeups S20; current-semester content UNVERIFIED).

**d2l.ai** section 8.4 builds the RNN from scratch but uses framework autograd for gradients; it teaches global-norm clipping `g <- min(1, theta/||g||) g` and shows that training without clipping spikes; section 8.5 covers the BPTT math (contents not re-read, UNVERIFIED). https://d2l.ai/chapter_recurrent-neural-networks/rnn-scratch.html

### C2. BPTT for a vanilla tanh RNN with softmax output

Row-vector, batched convention (B sequences, T steps, inputs as token ids):

```
h_0 given (zeros or carried)
a_t = E[x_t] + h_{t-1} Whh + bh          # E = Wxh as an embedding table, shape (V,H); E[x_t] is (B,H)
h_t = tanh(a_t)
z_t = h_t Why + by                       # (B,V)
p_t = softmax(z_t)
L   = -(1/(B T)) sum_{t,b} log p_t[b, y_t[b]]
```

Backward, for t = T..1 with `dh_next = 0` at t = T:

```
dz_t   = (p_t - onehot(y_t)) / (B T)
dWhy  += h_t^T dz_t ;  dby += sum_b dz_t
dh_t   = dz_t Why^T + dh_next            # two paths into h_t: the output at t and the state at t+1
da_t   = (1 - h_t^2) * dh_t
dbh   += sum_b da_t
dWhh  += h_{t-1}^T da_t
dE[x_t] += da_t                          # scatter-add over repeated token ids (np.add.at)
dh_next = da_t Whh^T
```

The gist is the B = 1, column-vector, summed-loss version of this. Classic mistakes: overwriting instead of accumulating the shared weights across time; forgetting `dh_next`; using `h_{t}` instead of `h_{t-1}` in `dWhh`; plain fancy-index `+=` for the embedding grad; mixing sum and mean normalizations between loss and gradient.

**Truncated BPTT and carried state.** Process the stream in chunks of length T. Carry `h_T` into the next chunk as its `h_0` but treat it as a constant (the gist returns `hs[len(inputs)-1]` and passes it back in; with autograd this is `h.detach()`). Gradients flow at most T steps; the forward state sees unbounded history. With random-offset batches the state cannot be carried and `h_0 = 0` each batch; with B parallel contiguous streams it can.

**Gradient clipping.** Gist: elementwise `np.clip(g, -5, 5)`. Standard now: global-norm clipping (Pascanu, Mikolov, Bengio 2013, arXiv:1211.5063; [DOC] `torch.nn.utils.clip_grad_norm_`: "The norm is computed over the norms of the individual gradients of all parameters, as if the norms of the individual gradients were concatenated into a single vector"). Norm clipping keeps the direction; value clipping does not.

**Initialization.** Gist: `N(0, 0.01^2)` for all weights. [DOC] `torch.nn.RNN`: all weights and biases `U(-sqrt(k), sqrt(k))` with `k = 1/hidden_size`. For Whh, a scaled orthogonal matrix (Saxe et al. 2013, arXiv:1312.6120) or identity for ReLU RNNs (Le, Jaitly, Hinton 2015, arXiv:1504.00941) holds gradient norm better (papers not re-read today, UNVERIFIED). Output layer `1/sqrt(H)` scale so the initial loss is near `log V`.

**Optimizer.** Gist: Adagrad, lr 0.1. Sensible now: Adam (lr about 1e-3 to 3e-3) with global-norm clipping; it reaches a much lower loss in the same wall time in the measurements below. Adagrad is still a good first optimizer to write (three lines) and matches the gist; Adam as the follow-up.

**Exploding/vanishing, with numbers** [RUN, H = 64, 50 steps, `Whh = scale * Q`, Q random orthogonal, norm of the backpropagated `dh` after k steps back]:

| scale | k=1 | k=10 | k=25 | k=50 |
|---|---|---|---|---|
| 0.5 (tanh) | 0.42 | 1.2e-4 | 1.9e-10 | 6.0e-20 |
| 1.0 (tanh) | 0.77 | 5.5e-2 | 7.8e-4 | 1.2e-6 |
| 1.5 (tanh) | 0.97 | 0.67 | 0.47 | 0.43 |
| 3.0 (tanh) | 1.3 | 9.5 | 3.9e2 | 7.0e5 |
| linear RNN 0.9 / 1.0 / 1.1, k=50 | 5.2e-3 / 1.0 / 1.2e2 (exactly `scale**50`) | | | |

The Jacobian per step is `diag(1 - h_t^2) Whh^T`; its norm is at most `scale` and shrinks further when units saturate, so even scale 1.0 vanishes with tanh. A lesson can have the learner compute these norms from their own backward pass and match a table.

### C3. What trains in 10 to 30 seconds on a laptop CPU

[RUN, M1 Max, NumPy 2.5.4 float64, one process; corpus = first 200,000 ASCII characters, lowercased, of Python's bundled language-reference text (`pydoc_data.topics`), vocab 69, uniform loss `ln 69 = 4.23`. The course should ship its own small corpus; these numbers size the task, they are not thresholds for that corpus.]

| Setup | Speed | Loss per char |
|---|---|---|
| Gist-faithful: B=1, H=100, T=25, Adagrad 0.1, value clip 5, carried state | about 1,080 iterations/s | smoothed: 3.15 at 0.4 s, 2.54 at 2.3 s, about 2.25 to 2.6 (noisy) at 10 s |
| Batched manual BPTT: B=32, H=128, T=32, Adam 3e-3, norm clip 1.0, orthogonal Whh | about 170 steps/s | 2.73 at 0.5 s, 2.06 at 2.2 s, 1.71 at 5.4 s, 1.51 at 10 s, 1.44 at 15 s |
| Batched, H=64, 600 steps | 2.4 s total | 2.08 |

- At loss about 1.5 the samples are word-like with correct spacing and frequent real words; at about 2.3 (the gist after 10 s) they are letter-frequency mush with some structure. The batched Adam version is the one that gives a visibly good result inside the time budget.
- Determinism [RUN]: with `np.random.default_rng(seed)` for init and batch sampling, two runs give bit-identical losses on the same machine. Across machines, BLAS differences change low-order bits and trajectories drift after hundreds of steps, so a judge should (a) check gradients and the first one to three steps tightly against a reference (rtol about 1e-9 in float64) and (b) check the trained loss with a threshold that has margin (for example "below 1.9 after 1,500 steps" when the reference reaches 1.6), never an exact value.
- A names dataset (makemore style, about 32k names, V = 27) is the other good target: sequences are short, loss moves from 3.3 to about 2.2 quickly, and samples are easy to judge by eye (UNVERIFIED timing; not run today, no local copy).
- Pure Python is out for this part [RUN]: one batched `tanh(x @ W + b)` step for B=32, H=128 takes 24 ms in pure Python lists versus 26 microseconds in NumPy, so one B=32, T=32 training step would take seconds.

### C4. Extensions

- Batching: belongs in the core. It is the step from the gist to something that trains well in the time budget, and it forces the shape reasoning (sums over the batch dim, scatter-add) that Part 3 automates.
- Gradient check of the BPTT code: core, before training.
- Sampling with temperature: core, cheap, and it is the visible payoff.
- Stacked (multi-layer) RNN: optional; small step once the cell is a function with `forward`/`backward`.
- LSTM/GRU cell backward: optional capstone for Part 2. LSTM backward is about 15 lines and shows the additive cell path that fixes vanishing gradients (rerun the gradient-norm table). GRU backward is long and error-prone by hand (11-785's known pain point); it makes a better showcase for Part 3 ("your autodiff does this for free") than a manual exercise.

---

## D. Existing from-scratch curricula

| Course | Sequence the learner builds | Array backend for autodiff | Checking | Given vs written | Pain points / critique |
|---|---|---|---|---|---|
| **MiniTorch** (Rush, Cornell Tech) https://minitorch.github.io/ | M0 operators, map/zip/reduce, modules. M1 scalar autodiff: `central_difference`, `Scalar` ops, `chain_rule`, `topological_sort`, `backpropagate`, train scalar MLP. M2 tensors: `index_to_position`, `to_index`, `TensorData.permute`, `shape_broadcast`, `broadcast_index`, `tensor_map/zip/reduce` over strides, tensor function forward then backward, train. M3 Numba-parallel map/zip/reduce, matmul, CUDA kernels. M4 conv1d/2d, pooling, softmax, MNIST LeNet. | **Own tensor** (flat storage + shape + strides); Numba for speed in M3. | pytest per task marker; Hypothesis property tests against `central_difference`; training logs in README. | Framework skeleton, tests, and visualizers given; students fill TODOs. | Pure-Python M2 tensors are slow ("Slow times are acceptable" in task 2.5); speed arrives only with Numba in M3 (targets: < 2 s/epoch CPU). No slicing, no reshape view rule (view needs contiguous), no negative strides. Repo last pushed 2024-08. No published critique found (searched; UNVERIFIED either way). |
| **CMU 10-714 needle** https://dlsyscourse.org/assignments/ (Fall 2026 dates on the page) | hw0 softmax regression + 2-layer net by hand (NumPy, C++). hw1 autodiff: forward and `gradient` for 12 ops (PowerScalar, EWiseDiv, DivScalar, MatMul, Summation, BroadcastTo, Reshape, Negate, Transpose, Log, Exp, EWisePow), topological sort, reverse mode, softmax loss, 2-layer net SGD. hw2 init, `nn` modules (Linear, LayerNorm, BatchNorm, Dropout, Residual, LogSumExp, SoftmaxLoss), SGD/Adam, data loaders, MLP-ResNet on MNIST. hw3 NDArray: Python `reshape`, `permute`, `broadcast_to`, `__getitem__` as stride edits; C++ and CUDA `Compact`, setitem, elementwise, reductions, matmul. hw4 port ops to the NDArray backend, add Tanh/Stack/Split, conv (flip, dilate, im2col via strides), ResNet9 on CIFAR-10, RNN, LSTM, Penn Treebank LM. | **NumPy first** (hw1-2: `import numpy as array_api`), **own NDArray later** (hw4 swaps the backend). | Local pytest with fixed values and numeric `gradient_check` (eps 1e-4, tol 1e-6); "mugrade" remote grader. | Class skeletons, test files, data loading given; all ops, engine, NDArray internals written. | Explicit broadcasting only (no implicit broadcast in ops), so shape bugs are the student's to find; NDArray `compact()` is called liberally for simplicity; graphs retain memory unless detached; C++/CUDA toolchain setup. Backward-as-graph gives higher order "for free". |
| **micrograd / Zero to Hero** https://github.com/karpathy/nn-zero-to-hero | L1 scalar `Value` engine + MLP. L2 bigram LM, intro to `torch.Tensor`. L3 MLP LM. L4 activations, gradients, BatchNorm. L5 manual backprop through the MLP at tensor level (C1). L6 WaveNet. L7 GPT. (L8 tokenizer.) | Scalars (micrograd); then **PyTorch** tensors with autograd as oracle. | Compare to PyTorch `.grad`; eyeballing loss and samples. | Everything typed along with the video. | No tensor autodiff is ever built; no RNN lecture in the series (the RNN reference is the 2015 gist). Deep graphs hit recursion limits in the DFS. |
| **fast.ai Part 2 "from the foundations"** https://course.fast.ai/Lessons/part2.html | Rule: use only Python and the standard library, and a library feature only after reimplementing it. Matrix multiply from nested lists, then elementwise, broadcasting, einsum; forward and backward of an MLP by hand; layers as classes with `backward`; then switch to PyTorch autograd, `nn.Module`, optimizers, DataLoader, Learner and callbacks (`miniai`). | Python lists briefly, then **PyTorch** tensors; autograd is not built. | Notebook asserts (`test_close`) against PyTorch. | Notebooks. | Breadth over engine depth: no strides, no autodiff engine. (Lesson-level details partly UNVERIFIED: the lesson index page lists topics, not the exact build order.) |
| **TinyTorch** (Janapa Reddi, MLSysBook) arXiv:2601.19107, https://mlsysbook.ai/tinytorch | 20 modules: 01 Tensor, 02 Activations, 03 Layers, 04 Losses, 05 DataLoader, 06 Autograd, 07 Optimizers, 08 Training, 09 Convolutions, 10 Tokenization, 11 Embeddings, 12 Attention, 13 Transformers, 14 Profiling, 15 Quantization, 16 Compression, 17 Acceleration, 18 Memoization (KV cache), 19 Benchmarking, 20 Capstone. Historical milestones (Perceptron, XOR, MNIST MLP, CIFAR CNN, Transformer text). | **NumPy-wrapped** `Tensor` (`np.array(..., dtype=np.float32)`); autograd added in module 06 by monkey-patching `Tensor` via `enable_autograd()`. | Unit + integration tests, NBGrader, milestone runs. | Scaffolded notebooks. | Paper states pure-Python parts are 100 to 10,000x slower than PyTorch and that "Empirical validation of learning outcomes remains future work". Strides/views are not implemented by the learner (NumPy does it). Autograd arrives after layers and losses, so earlier modules are retrofitted. |
| **JAX Autodidax** https://docs.jax.dev/en/latest/autodidax.html | Interpreter stack; `jvp`; `vmap`; jaxpr IR and tracing; `jit` to XLA; `linearize`, transpose, `vjp`, `grad`; `cond`. | **NumPy** for eval, XLA for jit. | Inline asserts in one long notebook; no exercises. | Read-along; nothing to fill in. | Dense; reverse mode appears late and only for a handful of primitives; no views or mutation. |
| **tinygrad / teenygrad** https://github.com/tinygrad/tinygrad | Not a course. Reading target: `Tensor` over a lazy UOp graph, gradient by pattern-matched rewrite rules, scheduler, codegen. | Own lazy IR; movement ops are IR nodes. | Its test suite. | n/a | Code is terse and changes fast (file layout today differs from older write-ups: gradient rules live in `tinygrad/mixin/gradient.py`); teenygrad stale since 2024-03. |
| **CMU 11-785 mytorch** https://deeplearning.cs.cmu.edu/ | HW1P1 MLP pieces (linear, activations, losses, SGD, BatchNorm) with hand-written backward; HW2P1 conv layers; HW3P1 RNN/GRU cells, BPTT, CTC, decoding; HW4P1 attention/transformer pieces (recent semesters); optional autograd bonus (`new_grad`). | **NumPy**; the autograd bonus works "directly with numpy arrays" "without the use of a 'Tensor' class" [SRC `CMU-IDeeL/new_grad` README]. | Local autograder + Autolab, fixed-value comparisons. | Detailed writeups with every formula; class skeletons. | Layer-level backward (no general engine in the main track); long GRU derivation. Current-semester details UNVERIFIED (course index page did not expose assignment text). |
| **Stanford CS231n** https://cs231n.github.io/ (Spring 2026) | A1 kNN, softmax, 2-layer and fully-connected nets (modular `forward`/`backward` layers in NumPy). A2 BatchNorm, Dropout, ConvNets, PyTorch, RNN captioning. A3 Transformer captioning, self-supervised learning, diffusion, CLIP/DINO. | **NumPy** layers with hand-written backward; then PyTorch. | Numeric gradient check per layer (`rel_error`), then training accuracy targets. | Solver, data, notebooks given. | "Isolated exercises, not cumulative framework construction" (TinyTorch paper's characterization). No engine, no tensor internals. |
| **d2l.ai** https://d2l.ai/ | "From scratch" sections (linear regression, softmax, MLP, RNN, attention) write the model and training loop but use framework autograd; math sections derive backprop and BPTT. | Framework tensors. | Reader runs cells. | Book code. | Not from-scratch below the model level. |
| **2025-2026 additions** | TinyTorch (above; classroom release Fall 2026 per its site). Karpathy microgpt (2026-02): pure-Python scalar-autograd GPT in about 200 lines. Blog series: "mosaic: Build a Tensor Library" (strides + offset views, 5 ops, autograd, MNIST MLP; single site, UNVERIFIED quality), DeeplyGrad (CuPy autograd with numeric checks). | varies | | | None of these has the learner implement the real reshape-view rule, dependency-count scheduling, or version counters. |

Summary of the backend question: own tensor from the start: MiniTorch. NumPy first then own NDArray: needle. NumPy or NumPy-wrapped throughout: TinyTorch, 11-785, CS231n, Autodidax, HIPS autograd/autodidact. Scalars: micrograd, microgpt. Framework tensors: fast.ai, d2l, makemore part 4.

Gap this course can fill: no surveyed course teaches the actual NumPy/PyTorch reshape-as-view algorithm, the stride-0 reduction trick, TensorIterator-style dimension reordering/coalescing, the dependency-count ready queue, central `sum_to` un-broadcasting, or saved-tensor version checks.

---

## E. Design tensions and recommendations

### E1. Storage for the learner's tensor

Measurements [RUN, CPython 3.15.2, M1 Max]:

| Operation | Pure Python | NumPy |
|---|---|---|
| elementwise add, 1e5 float64 | list comprehension 2.9 ms; `array.array` 5.0 ms; `memoryview('d')` 5.4 ms; strided double loop with index arithmetic 6.2 ms; strided with slice-per-row inner loop 4.0 ms | 0.026 ms |
| matmul 64x64 | 10 ms | 0.003 ms |
| matmul 128x128 | 80 ms | 0.015 ms |
| `tanh(x @ W + b)`, B=32, H=128 | 24 ms | 0.026 ms raw; **0.045 ms** with a learner-style tensor that keeps a flat 1-D NumPy buffer, computes broadcast/compact gather indices from `offset + sum(arange(n_k) * strides[k])`, and calls flat kernels |

Pure Python is 100 to 200x slower on elementwise work and 3,000 to 5,000x slower on matmul. `array.array`, `bytearray` + `struct`, and `memoryview` are not faster than lists (every element access boxes a float); they only add byte-level realism. A flat-NumPy-buffer design that does all shape/stride logic in the learner's Python costs under 2x raw NumPy.

**Recommendation: flat 1-D NumPy buffer as raw storage, behind a small `Storage` class, with a strict rule that NumPy is only ever used on 1-D buffers.** All of shape, strides, offset, views, contiguity, the reshape rule, broadcasting, index math, and reduction layout are the learner's Python. Concretely:

1. First lessons (element access, `tolist`, views, contiguity, reshape rule, broadcasting shapes): no kernels at all, only metadata and single-element reads. Storage type is irrelevant; tests are exact.
2. Iteration lessons: the learner writes the pure-Python odometer loop (A5) for unary, binary, and reduce. Judged on small tensors. This is the honest mechanism.
3. A "make it fast" lesson, mirroring needle hw3 (structure in Python, flat kernels native) and MiniTorch M3: replace the odometer with (a) `flat_index(shape, strides, offset)` built from the stride formula with 1-D `arange`s, (b) `buf[idx]` gather to compact, (c) 1-D ufunc inner loops on compact buffers, (d) a provided or wrapped flat matmul kernel `(a_flat, b_flat, n, m, p)`. The learner's stride arithmetic still decides every element address; NumPy only executes the inner loop, as C does in the real libraries.
4. Strides in elements (PyTorch convention); one exercise converts to NumPy byte strides and checks against `ndarray.strides`.

Why not pure Python end to end: Part 3's milestone (train the RNN with the learner's autodiff on the learner's tensor) would take seconds per step. Why not start on N-D NumPy: nothing is left to learn. `array.array('d')` is a reasonable storage for steps 1 and 2 if a zero-dependency start is wanted, but it must be swapped before any training, so starting with a 1-D NumPy buffer avoids a migration. Because the app does no cheat prevention, the "1-D only" rule is a stated convention, enforced at most by a provided `Storage` wrapper that exposes only flat operations.

### E2. What Part 3's autodiff runs on

Precedents: MiniTorch runs autodiff on the student's own tensor from the start; needle builds autodiff on NumPy first and swaps in the student's NDArray two homeworks later behind an `array_api` name; TinyTorch, 11-785, CS231n, HIPS autograd, and Autodidax stay on NumPy.

What goes wrong on the learner's own tensor: every Part 1 bug shows up as a wrong gradient and the learner debugs two layers at once; missing ops block progress (the engine needs `sum` with axis/keepdim, `broadcast_to`, `reshape`, `permute`, batched `matmul`, basic and integer `getitem`, an accumulating scatter, `where`, comparisons); speed. What goes wrong on NumPy/torch arrays: Part 1 becomes a detour; the learner never sees why `expand` is stride 0 and its VJP is `sum_to`, why `reshape` backward is a reshape, or what a version counter protects; with torch arrays the oracle and the substrate are the same thing.

**Recommendation: run Part 3 on the learner's own tensor, written against a narrow, explicit op surface (the Part 1 public API), with a provided reference implementation of that same API as a fallback and as the default substrate for unit-level judge tests.** Each VJP problem is then judged with the reference tensor underneath (a failure is an autodiff bug), and the milestone problems run on the learner's own tensor (integration). This is needle's backend swap made explicit, and it also lets a learner with gaps in Part 1 continue. Write backward formulas in tensor ops, not raw buffer math, so `create_graph` works (needle's rule). Do un-broadcasting once in the engine with `sum_to`, as PyTorch does, after first having the learner write it inside two or three VJPs by hand to feel the bug.

### E3. What Part 2's RNN runs on

**Recommendation: plain NumPy arrays in float64, no autograd anywhere in the learner's code.** Reasons: the reference text (the gist) is NumPy; the lesson is the calculus and the shape reasoning, which should not be tangled with the learner's own tensor bugs; float64 makes finite-difference checks sharp (B4 table); it trains to a good loss in 10 to 15 s (C3). Using PyTorch tensors with autograd off adds nothing over NumPy and blurs the "no autograd" point; PyTorch's role is in the judge, as the oracle (`torch.autograd` in float64 on the same parameters). Using the learner's tensor here would make Part 2 depend on Part 1 being complete and fast.

To keep the three parts connected: end Part 2 with one bridging problem that runs the same forward pass on the learner's tensor and matches the NumPy loss, and design the Part 2 code as `cell_forward`/`cell_backward` functions with caches so Part 3 can compare gradient-for-gradient.

### E4. Final milestones

- **Part 1 (tensor):** (a) a differential test battery: random chains of view ops (`permute`, slice with steps, `expand`, `reshape`/`view`, `unsqueeze`) applied to the learner's tensor and to NumPy, comparing `tolist()`, shape, element strides (`ndarray.strides / itemsize`), contiguity flags, and whether the result shares memory. (b) A forward-only neural computation done entirely on the learner's tensor: the batched RNN forward and loss (or an MLP forward) with given weights, matching a NumPy reference to 1e-12. (c) Optional showpiece: sliding-window (`unfold`) convolution or a moving average with zero copies.
- **Part 2 (RNN):** gradient check passes for every parameter (relative error < 1e-6 in float64) and matches `torch.autograd`; then the batched char-RNN trains from loss about `ln V` to below a threshold in about 10 to 15 s and prints samples that look like the corpus; plus the vanishing/exploding table reproduced from the learner's own backward pass, with and without clipping.
- **Part 3 (autodiff):** the learner writes only the RNN forward pass on their own tensor, calls `loss.backward()`, and (a) every parameter gradient matches their Part 2 manual gradients and PyTorch to about 1e-9, (b) training reproduces the Part 2 loss curve step for step in float64 (first steps tightly, final loss by threshold), (c) swapping the cell for a GRU or LSTM trains with no new backward code. Stretch: `create_graph=True` gives a Hessian-vector product that matches finite differences of the gradient; an in-place write to a saved tensor raises the version-counter error; the same engine passes a mini `gradcheck` the learner wrote.

---

## Could not verify

- ezyang's PyTorch internals post was not re-fetched; the storage/offset/strides description is from the official tensor view docs plus source.
- `derivatives.yaml` on `main` lists `matmul: matmul_backward(...)`, but no such function was found in `FunctionsManual.cpp` on `main`, and torch 2.15.0 on CPU shows matmul differentiated through its decomposition (`UnsafeViewBackward0`). Which path a given build uses is unconfirmed.
- NumPy pairwise summation in `add.reduce` (from memory).
- That needle's retained graphs are a common memory problem for students, and that MiniTorch's `view` requires a contiguous tensor (both from memory).
- Published critiques of MiniTorch: none found.
- fast.ai Part 2 exact build order per lesson; 11-785 current-semester P1 contents; whether CS231n 2026's `RNN_Captioning_pytorch` still requires hand-written backward functions; CS231n's exact expected error thresholds; d2l section 8.5 contents.
- TinyTorch paper sections 7 and 8 (limitations) were not read (fetch truncated).
- Papers cited for clipping and initialization (arXiv:1211.5063, 1312.6120, 1504.00941) were not re-read.
- microgpt details and the "mosaic" tensor tutorial are from secondary sources.
- Loss numbers in C3 are for a local stand-in corpus; thresholds must be re-measured on the corpus the course ships. Names-dataset timing was not run.
- Cross-machine determinism of NumPy training runs (only same-machine bit-equality was observed).
