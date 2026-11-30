In this module you build `dyad`, a tensor library that works the way PyTorch does, in one Python file that grows over 28 lessons. This page is the map: the machine every lesson works on, its vocabulary, and where each lesson sits. When the last lesson is accepted, your own file runs this:

```python
import dyad as dd

x = dd.arange(12).float().view(3, 4)
v = x.mT[1:, ::2]                 # a view of a view: nothing is copied
v.shape, v.stride(), v.storage_offset()   # (3, 2), (1, 8), 1

w = dd.tensor([[0.5, -1.0, 0.0, 0.25], [0.1, 0.1, 0.1, 0.1]])
b = dd.tensor([0.5, -1.0])
h = (x @ w.mT + b).tanh()         # matmul, broadcasting, an elementwise kernel
h.sum(dim=0)                      # tensor([-1.3316,  1.4463])

v[0, 0] = 100.0                   # a write through the view
x[0]                              # tensor([  0., 100.,   2.,   3.])
```

Every line gives the result PyTorch gives, including the strides and the offset. No NumPy and no PyTorch are in the file.

![The three parts of the library and the lesson group that builds each piece of them.](assets/library-map.svg)

## 1. The machine

A **storage** is one flat row of **cells**, all of one dtype, numbered from 0. A cell's number is its **position**. A storage has no shape.

A **tensor** is a record of three things over a storage:

| field | meaning |
|---|---|
| **offset** | the position of the tensor's first element |
| **shape** | the size of each axis |
| **strides** | for each axis, how many cells to move when the index on that axis grows by 1 |

The element at index $(i_0, \ldots, i_k)$ is the cell at

$$
\text{offset} + \sum_{d} i_d \cdot \text{strides}[d] .
$$

This is the **address formula**, and it is the only way an element is ever found. Strides are counted in elements, as in PyTorch.

![Two tensors over one storage: `x` covers all twelve cells and `x[1:, ::2]` covers four of them.](assets/storage-and-views.svg)

A tensor is in **row-major** order, or **contiguous**, when its elements sit in consecutive cells with the last index moving fastest. `dd.tensor` makes tensors like that. Most operations of the memory and shape groups produce tensors that are not.

## 2. Views

A **view** is another record over the same storage. Slicing, transposing, adding an axis, and broadcasting all return views: they compute a new offset, shape, and strides, and read no cell. In Figure 2, `x[1:, ::2]` is the record (4, `(2, 2)`, `(4, 2)`) over the storage of `x`.

Two consequences run through the module.

- A write through any tensor changes the cells that every other tensor over that storage reads.
- A function that assumes row-major order returns wrong numbers on the first view it meets. Every read and every loop goes through the record.

The tensor a storage was first made for is the **base** of all its views. A view's `_base` is always that root, never an intermediate view.

## 3. Two halves

| half | owns | never does |
|---|---|---|
| the **front end**: `Tensor` and the module functions | the records, the rules for views, shapes, and dtypes | read or write a **buffer** |
| a **device** | memory (a buffer per storage) and every loop over it | decide a shape |

The front end hands a device one record per operand, `View(buffer, offset, shape, strides)`, and the device runs a **kernel**: one loop that walks all operands by their strides. By the time an elementwise kernel is called, all its operands have the same shape, because the front end has already broadcast them. Two later kernels differ: `matmul` gets three records with three shapes, and `take` gets a whole buffer and a record of positions in it. The first device is `python`: `array.array` buffers and Python loops that you write. Because nothing above the kernels knows what a buffer is, the last lessons can run the same library on a device whose buffers cannot be indexed at all.

## 4. The lessons

| group | lessons | what you build |
|---|---|---|
| memory | 1 to 11 | a device's memory and `Storage`; the record and the address formula; `dd.tensor`; indexing as views, writing one element through a view, then `None` and `...`; `permute`, `squeeze`, `unsqueeze`; the strided loop; the factories; contiguity and the strided copy; `as_strided` |
| shape | 12 and 13 | `expand` and broadcasting with stride 0; `view` and `reshape`, with the rule for when a reshape is free |
| computing | 14 to 26 | dtypes and promotion; elementwise kernels; comparisons; `where` and masks; overlapping views and in-place operations; reductions and `argmax`; `matmul`; indexing, `gather`, and writing with index tensors; `cat`, `stack`, `split` |
| devices | 27 | the device registry, `to(device)`, and the whole library on an opaque device |
| milestone | 28 | the forward pass and loss of a small RNN language model on your own library |

## 5. How the lessons work

- **One file.** Your solution to a lesson is the whole library so far. A lesson opens with your accepted file of the previous lesson plus empty stubs for the new pieces, and a submit also reruns the cases of the earlier lessons.
- **PyTorch is the reference.** Results are compared with PyTorch 2.15 on values and on the record: shape, strides, offset, whether storage is shared, and `_base`. A failure message names the rule the result breaks and shows both records.
- **Fixed names.** The judge and later lessons read `_storage`, `shape`, `_strides`, `_offset`, and `_base`, and call a few helpers by name. Each statement says which names must stay.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference version of that lesson's piece and go on. The lesson then shows as adopted, not solved.
