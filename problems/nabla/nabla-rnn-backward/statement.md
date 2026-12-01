After this lesson your autodiff engine computes exact backpropagation through time for a recurrent language model from a 20-line forward pass alone, with zero hand-written backward equations, and trains the model end to end with SGD. This is the milestone of `nabla`: every operation you built across the module (embedding indexing, `matmul`, broadcasting, `tanh`, `stack`, `cross_entropy`, fan-out accumulation, and `backward()`) works together on a real sequence model.

## What is already in your file

Everything the RNN and training loop need is already in your engine:

- Differentiable ops: integer-tensor indexing `E[idx]`, `@` (`matmul`), `+` (with bias broadcasting), `.tanh()`, `stack(..., dim=1)`, `cross_entropy`, `Tensor.backward()`, and `zeros`.
- Verification tool: `gradcheck`.
- **Given complete in this lesson:** `init_rnn_params(vocab_size, embed_dim, hidden_dim, rng, dtype=dd.float64, device=None)` under `# ---- nabla-rnn-backward (given) ----`. It returns a dict of six leaf `Tensor`s with `requires_grad=True`: `"E"` `(V, D)`, `"W"` `(D, H)`, `"U"` `(H, H)`, `"b"` `(H,)`, `"V"` `(H, V)`, and `"c"` `(V,)`.

Search the file for `# ---- nabla-rnn-backward ----`: all three stubs (`rnn_forward`, `rnn_loss`, and `train_rnn_sgd`) sit together at the bottom of the file.

## Mental model

In `backprop-by-hand` you derived and coded ~100 lines of backward equations for a single-layer tanh RNN: caching every step's state, routing `dh_next` across time steps, accumulating weight gradients across shared steps, and scatter-adding repeated embedding rows. With `nabla`, every one of those mechanics already lives inside the computation graph:

- Calling `E[tokens[:, t]]` attaches `IndexBackward`, which scatter-adds gradients for repeated token IDs.
- Reusing `W`, `U`, `b`, `V`, `c` across $T$ steps creates fan-out edges into each parameter's `AccumulateGrad` sink, so `Engine._run_topo` sums contributions from every step automatically.
- Threading $h_t = \tanh(x_t W + h_{t-1} U + b)$ through time chains `TanhBackward` and `MatmulBackward` nodes from $t = T - 1$ back to $t = 0$, implementing BPTT with zero backward code.
- Stacking step logits with `stack(steps, dim=1)` and calling `cross_entropy(logits, targets)` connects the loss directly to every step's logits via `CrossEntropyBackward` and `StackBackward`.

**Why SGD updates `p.data` in place instead of writing `params[k] = p - lr * p.grad`.** Two subtle autograd traps break naive training loops:

1. **Rebinding destroys leaves.** Writing `params[k] = p - lr * p.grad` while `_grad_enabled` is true creates a new **non-leaf** `Tensor` whose `grad_fn` points back to the previous step's graph. On the next iteration, `loss.backward()` does not populate `.grad` on a non-leaf tensor (leaving `p.grad` as `None`), and the graph grows unboundedly across steps.
2. **In-place updates on `.data` stay leaf-safe.** Mutating the underlying `dyad` tensor via `p.data.sub_(p.grad.data * lr)` (or `p.data.add_(p.grad.data * (-lr))`) updates parameter values in place without recording a graph edge, keeps `p` as the exact same leaf `Tensor` with `requires_grad=True`, and stays forward-compatible with version-counter checks on leaf tensors later in the course.
3. **Zeroing `.grad` every step.** Because `AccumulateGrad` adds into `p.grad`, setting `p.grad = None` before each step prevents gradients from previous iterations from leaking into the current update.

> [!CHECK Suppose `train_rnn_sgd` updates a parameter with `params[k] = params[k] - lr * params[k].grad` instead of updating `p.data` in place. What happens on iteration 2 when `loss.backward()` runs?]
> Because `_grad_enabled` is `True`, `params[k] - lr * params[k].grad` creates a non-leaf `Tensor` with a `SubBackward` `grad_fn`. On iteration 2, `loss.backward()` only writes `.grad` on leaf tensors, so `params[k].grad` remains `None` and the update crashes (and the computation graph stays chained across iterations).

## Specification

Write `rnn_forward`, `rnn_loss`, and `train_rnn_sgd`.

```python
def rnn_forward(tokens, h0, params): ...
def rnn_loss(tokens, targets, h0, params): ...
def train_rnn_sgd(params, tokens, targets, *, steps, lr=0.1): ...
```

### `rnn_forward(tokens, h0, params)`

Runs the forward pass of the single-layer tanh RNN language model over $T \ge 1$ steps and returns `(logits, h_last)`.

| argument | shape | dtype | role |
|---|---|---|---|
| `tokens` | `(B, T)` | int64 (`Tensor` or `dd.Tensor`) | input token IDs |
| `h0` | `(B, H)` | float `Tensor` | initial hidden state |
| `params["E"]` | `(V, D)` | float `Tensor` | token embedding table |
| `params["W"]` | `(D, H)` | float `Tensor` | input-to-hidden weights |
| `params["U"]` | `(H, H)` | float `Tensor` | hidden-to-hidden weights |
| `params["b"]` | `(H,)` | float `Tensor` | hidden bias |
| `params["V"]` | `(H, V)` | float `Tensor` | hidden-to-logits weights |
| `params["c"]` | `(V,)` | float `Tensor` | logits bias |

Starting with $h = h_0$, for each step $t = 0, \dots, T - 1$:

1. Look up $x_t = E[\text{tokens}[:, t]]$, shape `(B, D)`.
2. Update $h = \tanh(x_t W + h U + b)$, shape `(B, H)`.
3. Project $\text{logits}_t = h V + c$, shape `(B, V)`.

Stack the $T$ step logits along axis `1` to form `logits` of shape `(B, T, V)` and return `(logits, h)`.

### `rnn_loss(tokens, targets, h0, params)`

Takes the arguments of `rnn_forward` plus `targets` (an int64 `Tensor` or `dd.Tensor` of shape `(B, T)`). Runs `rnn_forward`, evaluates the mean cross-entropy loss over all $B \cdot T$ positions against `targets`, and returns `(loss, h_last)`.

### `train_rnn_sgd(params, tokens, targets, *, steps, lr=0.1)`

Trains `params` in place for `steps` iterations of plain gradient descent with learning rate `lr` (default `0.1`), returning a list of `steps` Python floats containing the pre-update loss at each iteration.

- Raise `ValueError` if `steps < 0`. When `steps == 0`, return an empty list without modifying `params`.
- Accept `tokens` and `targets` as either `nabla.Tensor` or `dd.Tensor` of shape `(B, T)`.
- Infer batch size $B$ from `tokens`, hidden width $H$ and dtype/device from the model parameters.
- On each of the `steps` iterations:
  1. Clear stale gradients on every parameter in `params` before the step.
  2. Start from a fresh zero initial hidden state of shape `(B, H)` matching the parameters' dtype and device.
  3. Run `rnn_loss`, record the scalar loss value **before** updating weights, and call `backward()` on the loss.
  4. Mutate each parameter's underlying `dyad` tensor in place by subtracting `lr` times its gradient data, keeping every `params[k]` as the same leaf `Tensor` object (and same `.data` object with an incremented version counter), with `requires_grad=True` and `grad_fn=None`.

## Verification

Check your implementation on distinct axis sizes (`B = 2, T = 3, D = 4, V = 5, H = 6`, float64) with `tokens = [[0, 1, 2], [2, 0, 4]]` and `targets = [[1, 2, 3], [0, 4, 1]]`:

1. With `params = init_rnn_params(5, 4, 6, random.Random(7), dtype=dd.float64)` and `h0 = zeros((2, 6), dtype=dd.float64, requires_grad=True)`:
   - `rnn_forward` returns `logits` `(2, 3, 5)` and `h_last` `(2, 6)` with `h_last[0] ≈ [-0.3381, 0.1220, 0.4748, -0.1219, -0.2676, -0.3323]`.
   - `rnn_loss` yields `1.563975`. After `loss.backward()`, the L2 norms of the six parameter gradients are `E: 0.483179`, `W: 0.372967`, `U: 0.106626`, `b: 0.340081`, `V: 0.215437`, `c: 0.133177`.
2. With `params = init_rnn_params(5, 4, 6, random.Random(11), dtype=dd.float64)`, `train_rnn_sgd(params, tokens, targets, steps=25, lr=0.4)` drops the loss from `1.797863` (step 0) to `1.577466` (step 1), `0.589120` (step 12), and `0.229655` (step 24).

## Constraints

- `rnn_forward`, `rnn_loss`, and all parameter and `h0` gradients from `loss.backward()` are compared against PyTorch 2.15 in float64 (`rtol=1e-9, atol=1e-9`) and float32 (`rtol=1e-5, atol=1e-6`), and checked with `gradcheck` in float64.
- `train_rnn_sgd` is compared step for step against a PyTorch 2.15 float64 SGD loop (`rtol=1e-9, atol=1e-9`), and must drive loss below `0.25` on a shifted sequence with repeated tokens so greedy predictions match every target.
- Every parameter in `params` must remain the same leaf `Tensor` object (`requires_grad=True`, `grad_fn=None`) after `train_rnn_sgd`.
- No NumPy, PyTorch, JAX, MLX, Autograd, or TensorFlow in your file.

## Why this matters

This milestone is the payoff of reverse-mode automatic differentiation: writing only the 20-line forward recurrence reproduces every gradient of the hand-derived BPTT pass to float64 precision. Changing the architecture later (a GRU, an LSTM, or a Transformer block) requires changing only those forward lines while the autodiff engine handles every derivative automatically.
