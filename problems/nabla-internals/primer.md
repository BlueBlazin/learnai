In this module you upgrade `nabla` from a working reverse-mode engine to PyTorch's real autograd internals, continuing the same `nabla.py` file across 12 lessons. This page shows what the finished library runs, the runtime machinery every lesson extends, and where each lesson sits. When the final lesson is accepted, your file runs all four of these with zero hand-written backward equations:

```python
import random
import dyad as dd
import nabla as nb

# 1. 10,000-node non-recursive backward pass (ReadyQueue + dependency counts)
x = nb.tensor(0.5, dtype=dd.float64, requires_grad=True)
y = x
for _ in range(10_000):
    y = y + 1.0
y.backward()
y.item(), x.grad.item()            # (10000.5, 1.0)

# 2. Second derivatives and Hessian-vector products via create_graph=True
a = nb.tensor([2.0, -3.0], dtype=dd.float64, requires_grad=True)
v = nb.tensor([1.0, 2.0], dtype=dd.float64)
grad_a, hv = nb.hvp(lambda t: (t ** 3).sum(), a, v)
grad_a.tolist(), hv.tolist()       # ([12.0, 27.0], [12.0, -36.0])

# 3. Stale storage version detection on in-place mutation
w = nb.tensor([2.0, 3.0], dtype=dd.float64, requires_grad=True)
z = w.exp()
z.add_(1.0)
# z.sum().backward() -> RuntimeError: modified by an inplace operation (version 1; expected 0)

# 4. Forward-only LSTM language model trained with Adam and gradient clipping
seq = [0, 1, 2, 3, 1, 2, 0, 3]
tokens = dd.tensor([seq[:-1]], dtype=dd.int64)
targets = dd.tensor([seq[1:]], dtype=dd.int64)
_, losses = nb.train_gated_lm(
    "lstm", vocab_size=4, embed_dim=6, hidden_dim=8,
    tokens=tokens, targets=targets, steps=40, lr=0.1, generator=random.Random(0),
)
round(losses[0], 4), round(losses[-1], 4)  # (1.3997, 0.0017)
```

`nabla-internals` continues the `nabla` chain directly after `nabla-rnn-backward`. If you start here without completing the earlier `nabla` track first, your editor is seeded automatically with the complete `nabla` library up to `nabla-rnn-backward`, and `import dyad as dd` provides the complete reference `dyad` library. No NumPy, PyTorch, JAX, MLX, or other autodiff library appears anywhere in the file.

![The four lesson groups that upgrade nabla with PyTorch's real engine internals and training stack.](assets/module-map.svg)

## 1. The runtime machine

The earlier `nabla` lessons built the graph abstraction: `Tensor` wraps `dyad.Tensor`, each differentiable op creates a `Node` with `next_edges` of `Edge(function, input_nr)` and `input_metadata`, and `Engine._run_topo` walks a static topological sort.

Real autograd engines manage four runtime concerns on top of that graph:

| concern | mechanism | what it buys |
|---|---|---|
| dynamic scheduling | `compute_dependencies`, `InputBuffer`, `ReadyQueue` (max-heap by `sequence_nr`) | iterative $O(V + E)$ execution with newest-first scheduling and zero recursion |
| memory lifetime | `Node.release_variables()`, `retain_graph`, `no_grad()`, `detach()` | frees saved activations immediately after each node runs and cuts unneeded graph edges |
| mutation and higher order | storage `_version` stamps, `nabla.grad` subgraph pruning, `create_graph=True` | rejects silent in-place corruption, skips irrelevant branches, and differentiates through backward |
| extensibility and training | `register_hook`, `DualTensor` forward mode, `Module`, `SGD`/`Adam`, truncated BPTT, `GRUCell`/`LSTMCell` | intercepts gradients, computes directional JVPs, and trains recurrent models from forward code alone |

Every backward `Node` already carries `sequence_nr`, `_saved`, `_freed`, and `_hooks`, and every backward formula is written using differentiable `nabla` operations. Because of those early design choices, higher-order gradients and eager variable release slot directly into the existing graph without rewriting any operation's backward formula.

## 2. The lessons

| group | lessons | what you build |
|---|---|---|
| engine and lifetime | 1 to 3 | `InputBuffer`, `ReadyQueue`, `compute_dependencies`, `Engine._run_ready_queue`; `Node.release_variables` and `retain_graph`; `no_grad`, `enable_grad`, `set_grad_enabled`, `detach`, `requires_grad_` |
| safety and higher order | 4 to 6 | in-place ops with storage `_version` checks and leaf refusal; subgraph-pruned `nabla.grad`; `create_graph=True`, `hvp`, and `gradgradcheck` |
| hooks and forward mode | 7 to 8 | `HookHandle`, `register_hook`, and `retain_grad` built as a hook; `DualTensor` and forward-mode `jvp` |
| training stack and gated cells | 9 to 12 | `Parameter`, `Module`, `Linear`, `Embedding`; `SGD` and `Adam`; `clip_grad_norm_` and truncated BPTT; forward-only `GRUCell` and `LSTMCell` |

## 3. How the lessons work

- **One continuing file.** Your solution is still the single `nabla.py` file. Each lesson seeds from your accepted file of the previous lesson (or from the reference `nabla-rnn-backward` file if you begin here), and every submit reruns all earlier lessons in the chain as regression checks.
- **Provided `dyad`.** `import dyad as dd` loads the complete reference `dyad` library in your solution, in tests, and in the scratchpad.
- **PyTorch 2.15 is the reference.** Scheduling order, error conditions, saved-tensor freeing, version-counter checks, higher-order derivatives, and gated-cell gradients are checked against PyTorch 2.15 and float64 finite differences.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference implementation of that lesson's piece and continue. The lesson then shows as adopted, not solved.
