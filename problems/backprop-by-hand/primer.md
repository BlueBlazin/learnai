In this module you build `backprop`, a NumPy library that derives and computes every gradient of a recurrent language model by hand, in one Python file that grows over 8 lessons. This page is the map: the finished library in use, the forward/backward convention every layer shares, and where each lesson sits. When the training milestone is accepted, your own file runs this:

```python
import numpy as np
import backprop as bp

seq = [0, 1, 2, 3, 1, 2, 0, 3, 2, 1]
tokens = np.array([seq[:-1]], dtype=np.int64)
targets = np.array([seq[1:]], dtype=np.int64)

rng = np.random.default_rng(0)
params = bp.init_rnn_params(4, 8, 16, rng)
trained, losses = bp.train_rnn(params, tokens, targets, steps=200, lr=0.05)

losses[0], losses[-1]                                   # (1.3542, 0.000109)
bp.greedy_generate(trained, start_token=0, length=10)   # [0, 1, 2, 3, 1, 2, 0, 3, 2, 1]
```

Every gradient matches finite differences and `torch.autograd` in float64. No autodiff library appears anywhere in the file.

![The four groups of lessons that build the backprop library.](assets/module-map.svg)

## 1. The machine: forward, cache, backward

Every differentiable layer in `backprop` is a pair of pure functions connected by an opaque `cache`:

- `layer_forward(*inputs)` computes the forward output and returns `(out, cache)`. The `cache` holds whatever intermediate values the backward pass will need (for example, inputs, weights, or the forward output itself).
- `layer_backward(dout, cache)` receives the **upstream gradient** `dout`, which is $\partial L / \partial \text{out}$ for some scalar loss $L$ downstream, and the `cache` from the matching forward call. It returns the **local gradients** $\partial L / \partial x_i$ with respect to each differentiable input, with the exact same shape as that input.

![Forward passes outputs right and a cache down; backward consumes the upstream gradient and cache to return input gradients.](assets/forward-backward-cache.svg)

Two rules keep the library modular:

- **Caches are opaque.** Only `layer_backward` reads the cache returned by `layer_forward`. Later lessons and the judge never unpack an earlier lesson's cache, so you may store whatever tuple or dict you prefer and any reference piece can cleanly replace a learner piece.
- **Backward never mutates its cache.** Calling `layer_backward` twice with the same `cache` must return the same result.

When layers compose, the chain rule runs in reverse: the upstream gradient flowing into layer $k$ is the gradient returned by layer $k + 1$. When a value feeds two downstream paths (such as a recurrent hidden state used both for the output logits at step $t$ and for the next step $t + 1$, or weights shared across all $T$ time steps), its total gradient is the sum of the gradients arriving along all paths.

## 2. Why float64, central differences, and no autograd

All floating-point arrays in `backprop` use `numpy.float64` (and token or target indices use `int64`).

- **No autograd.** Importing `torch`, `jax`, `mlx`, `autograd`, or `tensorflow` is forbidden in your file. Writing every backward formula by hand forces you to track every transpose, sum over batch axes, scatter-add over repeated indices, and gradient path through time.
- **Central differences as your oracle.** Lesson 1 builds `numeric_grad(f, x, h)` using central differences, $(f(x + h e_i) - f(x - h e_i)) / (2h)$. Its truncation error is $O(h^2)$, compared to $O(h)$ for a one-sided difference.
- **Why float64.** In float32, rounding cancellation limits finite-difference relative error to around $10^{-5}$ to $10^{-4}$ on a network, even at the best step size, which is too coarse to catch subtle bugs. In float64 at $h = 10^{-5}$, central differences reach relative errors below $10^{-10}$, giving a crisp self-contained check for every layer you write afterward.

## 3. The lessons

| group | lessons | what you build |
|---|---|---|
| checking and layers | 1 to 3 | central-difference `numeric_grad`, `rel_error`, `check_grad`; batched `affine` and `tanh` forward/backward; numerically stable `softmax`, `log_softmax`, and mean cross-entropy forward/backward |
| recurrence and diagnosis | 4 to 6 | embedding lookup with `np.add.at` and one RNN step; unrolled forward pass and backpropagation through time (`bptt`); global L2 norm clipping and state-gradient norms across time |
| training milestone | 7 | bias-corrected `Adam`, `train_rnn`, and `greedy_generate` to memorize and replay a sequence |
| gated cell | 8 | `sigmoid`, one LSTM step forward/backward in PyTorch's `[i, f, g, o]` gate order, and comparing LSTM cell-gradient norms against the vanilla RNN |

## 4. How the lessons work

- **One file.** Your solution to a lesson is the whole `backprop.py` file so far. Each new lesson starts from your accepted file of the previous lesson with empty stubs inserted for the new functions, and every submit also reruns the cases of earlier lessons as regression checks.
- **Two oracles.** The judge checks your backward passes against both central finite differences and `torch.autograd` in float64, using non-square shapes and size-1 axes so transpose and reduction bugs fail loudly.
- **Stuck on one lesson.** After opening its editorial you can adopt the reference version of that lesson's piece and move on. The lesson then shows as adopted, not solved.
