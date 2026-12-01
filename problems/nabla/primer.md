In this module you build `nabla`, a reverse-mode automatic differentiation engine that works the way PyTorch's autograd does, in one Python file that grows over 15 lessons. This page is the map: the finished library in use, the machine every lesson works on, and where each lesson sits. When the last lesson is accepted, your own file runs this with zero hand-written backward equations:

```python
import random
import dyad as dd
import nabla as nb

rng = random.Random(0)
params = nb.init_rnn_params(vocab_size=4, embed_dim=6, hidden_dim=8, rng=rng)

seq = [0, 1, 2, 3, 1, 2, 0, 3]
tokens = dd.tensor([seq[:-1]], dtype=dd.int64)
targets = dd.tensor([seq[1:]], dtype=dd.int64)

h0 = nb.zeros((1, 8), dtype=dd.float64)
loss, _ = nb.rnn_loss(tokens, targets, h0, params)
loss.backward()

round(loss.item(), 4)         # 1.4463
type(loss.grad_fn).__name__   # 'CrossEntropyBackward'
params["E"].grad.shape        # (4, 6)
params["W"].grad.shape        # (6, 8)

losses = nb.train_rnn_sgd(params, tokens, targets, steps=40, lr=0.5)
round(losses[-1], 4)          # 0.0619
```

Every gradient matches `torch.autograd` and central finite differences in float64. A complete `dyad` library is provided automatically (`import dyad as dd`), so you do not need to finish the `dyad` module first. No NumPy, PyTorch, JAX, MLX, or other autodiff library appears anywhere in the file.

![The five lesson groups that build the nabla autodiff library.](assets/module-map.svg)

## 1. The machine: Tensors, Nodes, and Edges

`nabla` follows PyTorch's separation between **values** and **backward operations**.

| object | holds | role |
|---|---|---|
| `Tensor` | `data` (a `dyad.Tensor`), `requires_grad`, `grad`, `grad_fn`, `output_nr` | wraps a numerical array and links to the node that created it |
| `Node` | `next_edges`, `input_metadata`, `num_inputs`, `sequence_nr`, saved tensors | one backward operation in the directed acyclic graph (DAG) |
| `Edge` | `(function, input_nr)` | a directed link from a consumer `Node` to the producer `Node` and gradient slot of one forward input |
| `AccumulateGrad` | `variable` (a leaf `Tensor`) | a sink `Node` with no outgoing edges that adds incoming gradients into a leaf tensor's `.grad` |

During the forward pass, every differentiable operation computes its output using `dyad` arithmetic on `.data`. If gradient recording is enabled and any input requires gradients, the operation creates a backward `Node`, stores an `Edge` for each forward input in `next_edges`, saves whatever tensors its backward formula will need, and attaches that node to the output tensor's `.grad_fn`.

![A non-leaf Tensor links to its backward Node, which follows Edge tuples back to leaf AccumulateGrad sinks.](assets/tensor-node-edges.svg)

Three design rules carry through the entire module:

- **Leaves never own a `grad_fn`.** A leaf tensor created by the user has `grad_fn = None` and `is_leaf = True`. When an operation consumes a leaf that requires gradients, `_make_edge` lazily creates and caches a single `AccumulateGrad` sink on that leaf (`_grad_accumulator`) so every path back to the same leaf shares one sink.
- **Backward runs in reverse topological order.** When one tensor feeds multiple consumers (fan-out, such as `x * x` or a diamond), the engine sums all incoming gradients into a node's input slots before running `node.apply(...)` once.
- **Backward formulas use `nabla` operations, and un-broadcasting is central.** Every `Node.apply` is written with ordinary `nabla` tensor operations rather than raw `dyad` math, so enabling gradient recording during `backward()` in the next module (`nabla-internals`) yields higher-order derivatives without rewriting any operation. Un-broadcasting (`sum_to_size`) runs once in the engine against `input_metadata`.

## 2. The lessons

| group | lessons | what you build |
|---|---|---|
| engine core | 1 to 3 | `Tensor`, `Node`, `AccumulateGrad`, `_make_edge`, `AddBackward`, `MulBackward`; linear-chain `backward()`; `topo_sort` and DAG fan-out merging |
| gradcheck and arithmetic | 4 to 6 | float64 central-difference `gradcheck`; central `sum_to_size` un-broadcasting, `neg`, `sub`, `div`; `pow`, `sqrt`, `exp`, `log` with domain edges |
| shape, reductions, and selection | 7 to 9 | `view`, `reshape`, `permute`, `transpose`, `squeeze`, `unsqueeze`, `expand`; `sum` and `mean` with `dim`/`keepdim`; `amax`, `max(dim)`, `relu`, `maximum`, `where` |
| matrix, indexing, and multi-output | 10 to 12 | 1-D, 2-D, and batched broadcast `matmul`; slice, integer-tensor, and `gather` backward; `cat`, `stack`, `split`, `unbind` with `output_nr` and `input_nr` |
| losses, custom ops, and RNN | 13 to 15 | `tanh`, `sigmoid`, `logsumexp`, `log_softmax`, `cross_entropy`; public `Function` API with `save_for_backward`; forward-only RNN whose `backward()` matches PyTorch and trains |

## 3. How the lessons work

- **One file.** Your solution to each lesson is the whole `nabla.py` file so far. Opening a new lesson seeds your editor with your accepted file from the previous lesson plus empty stubs for the new pieces, and every submit reruns all earlier lessons as regression checks.
- **Provided `dyad`.** `import dyad as dd` loads the complete reference `dyad` library automatically in your solution, in tests, and in the scratchpad.
- **PyTorch is the reference.** Graph structure, error types, and gradients are checked against PyTorch 2.15 and float64 central finite differences using distinct axis sizes so transpose and broadcasting mistakes fail immediately.
- **Fixed names.** Later lessons and the judge read specific attributes (`data`, `requires_grad`, `grad`, `grad_fn`, `output_nr`, `is_leaf`, `next_edges`, `input_metadata`, `saved_tensors`) and a few shared helpers listed in each statement.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference version of that lesson's piece and move on. The lesson then shows as adopted, not solved.
