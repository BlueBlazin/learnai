After this lesson your library can unroll a tanh RNN language model across `T` time steps, run full Backpropagation Through Time (BPTT) to compute gradients for all six parameters and the initial hidden state `h0`, and evaluate the end-to-end mean cross-entropy loss and gradients in one call. This is the second lesson of the recurrence and diagnosis group.

## What is already in your file

From the earlier lessons, your file has `numeric_grad`, `rel_error`, `check_grad`, `affine_forward`, `affine_backward`, `softmax_cross_entropy_forward`, `softmax_cross_entropy_backward`, `rnn_step_forward`, and `rnn_step_backward`. This lesson composes those public functions directly without unpacking any earlier lesson's cache.

Search the file for the comment line `# ---- bptt ----`: all three stubs sit under it in one place.

## Mental model

A recurrent language model holds six shared parameter arrays in a dictionary `params`: embedding table `E` of shape `(vocab, D)`, input projection `W` of shape `(D, H)`, recurrent matrix `U` of shape `(H, H)`, hidden bias `b` of shape `(H,)`, output projection `V` of shape `(H, vocab)`, and output bias `c` of shape `(vocab,)`. Given a batch of token sequences `tokens` of shape `(B, T)` and initial state `h0` of shape `(B, H)`, the forward pass unrolls `T` steps from `t = 0` to `T - 1`:

$$
h_t = \tanh(E[\text{tokens}_{:, t}]\, W + h_{t-1}\, U + b), \qquad
\text{logits}_{:, t, :} = h_t\, V + c .
$$

At each step you call `rnn_step_forward` and `affine_forward` and record both opaque caches in lists. Stacking the `T` per-step logit arrays along `axis=1` yields `logits` of shape `(B, T, vocab)`, and the final hidden state is $h_{\text{last}} = h_T$.

Running the chain rule in reverse from `t = T - 1` down to `0` is **Backpropagation Through Time**. Two invariants govern every line of the backward loop:

1. **Two gradient paths merge at every hidden state $h_t$.** In the forward pass, $h_t$ feeds both the output projection at step $t$ (producing `logits[:, t]`) and the recurrent cell at step $t + 1$ (producing $h_{t+1}$). Therefore, the total gradient entering `rnn_step_backward` at step $t$ is the sum of both paths:

$$
dh_{\text{total}, t} = dh_{\text{out}, t} + dh_{\text{next}} ,
$$

where `dh_out` comes from `affine_backward(dlogits[:, t], out_caches[t])` and `dh_next` arrives from step $t + 1$ (initialized to `dh_last` if provided, or zeros otherwise). The `dh_prev` returned by `rnn_step_backward` becomes `dh_next` for step $t - 1$. After step `0` finishes, `dh_next` is `dh0`, the gradient with respect to `h0`.

2. **Shared weights accumulate across time.** Because the same six arrays `E, W, U, b, V, c` participate at every step `0..T-1`, each parameter's total gradient is the sum (`+=`) of its per-step gradients across all `T` steps. Overwriting `grads["W"] = dW_t` instead of accumulating drops every step except step `0`.

![Forward unrolls steps left to right; backward merges dh_out and dh_next at each hidden state and sums shared parameter gradients across time.](assets/bptt-unrolled.svg)

![Compare the direct loss path and recurrent path entering any hidden state across vanishing, balanced, and exploding spectral scales.](interactive:rnn-gradient-paths)

`rnn_loss_and_grads` connects the whole model: run `rnn_forward`, compute the mean cross-entropy loss across all `B * T` positions via `softmax_cross_entropy_forward`, get `dlogits` via `softmax_cross_entropy_backward`, and run `rnn_backward(dlogits, cache)`. Because `softmax_cross_entropy_backward` already divides by `N = B * T`, every parameter gradient matches the mean loss automatically.

> [!CHECK In a 4-step RNN (`T = 4`) with `dh_last = None`, suppose you set `dlogits[:, 0:3] = 0` and only pass a non-zero gradient into `dlogits[:, 3]` (the final step). If your backward loop uses `dh_total = dh_out` instead of `dh_out + dh_next`, which steps contribute to `grads["U"]` and what is `dh0`?]
> Only step `3` contributes to `grads["U"]`, and `dh0` is all zeros. Dropping `dh_next` severs the recurrent link between steps, turning BPTT into a 1-step approximation so earlier steps never receive the gradient from step `3`.

## Specification

Write the bodies of the three stubs in the starter. Signatures are fixed, caches are opaque, and `rnn_backward` must never mutate its cache.

```python
def rnn_forward(tokens, h0, params): ...
def rnn_backward(dlogits, cache, dh_last=None): ...
def rnn_loss_and_grads(tokens, targets, h0, params): ...
```

### `rnn_forward(tokens, h0, params)`

- Convert `tokens` with `np.asarray(tokens)` and require an integer dtype (`np.issubdtype(t.dtype, np.integer)`, rejecting floats and booleans) and 2-D non-empty shape `(B, T)` with `B >= 1` and `T >= 1`. Raise `ValueError` otherwise.
- Convert `h0` and all six arrays in `params` (`"E"`, `"W"`, `"U"`, `"b"`, `"V"`, `"c"`) to float64. Any invalid shape or out-of-range token ID raises `ValueError` (as enforced by `rnn_step_forward` and `affine_forward`).
- Return `(logits, h_last, cache)` where `logits` is float64 of shape `(B, T, vocab)`, `h_last` is float64 of shape `(B, H)`, and `cache` is an opaque object for `rnn_backward`.

### `rnn_backward(dlogits, cache, dh_last=None)`

- Convert `dlogits` to float64 and require `dlogits.shape == (B, T, vocab)`. If `dh_last` is `None`, initialize the incoming final-state gradient to zeros of shape `(B, H)`; otherwise convert `dh_last` to float64 and require `dh_last.shape == (B, H)`. Raise `ValueError` on any shape mismatch.
- Return `(grads, dh0)` where `grads` is a dict mapping `"E"`, `"W"`, `"U"`, `"b"`, `"V"`, `"c"` to float64 arrays matching `params` shapes, and `dh0` is float64 of shape `(B, H)`.
- Calling `rnn_backward` multiple times on the same `cache` (with different `dlogits` or `dh_last`) must return exact results every time.

### `rnn_loss_and_grads(tokens, targets, h0, params)`

- `tokens` and `targets` are 2-D integer arrays of shape `(B, T)`, `h0` is `(B, H)`, and `params` is the parameter dict of `rnn_forward`. Raise `ValueError` on invalid shapes, non-integer dtypes, or out-of-range token/target IDs.
- Compute the mean cross-entropy loss over all `B * T` positions using `rnn_forward`, `softmax_cross_entropy_forward`, `softmax_cross_entropy_backward`, and `rnn_backward` (with `dh_last=None`).
- Return `(loss, grads, h_last)` where `loss` is a Python `float`, `grads` is the parameter gradient dict, and `h_last` is float64 of shape `(B, H)`.

## Example

Let `B = 2`, `T = 3`, `vocab = 4`, `D = 2`, `H = 3`, with `h0 = np.zeros((2, 3))`, repeated tokens across batch and time, and small rounded parameters:

```python
tokens = np.array([[1, 2, 1], [0, 1, 3]])
targets = np.array([[2, 1, 0], [1, 3, 2]])
params = {
    "E": np.array([[0.24, -0.24], [0.33, -0.69], [0.83, -0.10], [0.27, 0.39]]),
    "W": np.array([[0.12, 0.09, -0.67], [-0.09, -0.27, 0.00]]),
    "U": np.array([[-1.35, -0.78, -0.15], [0.13, -0.10, -0.55], [-0.30, -0.21, -1.53]]),
    "b": np.array([0.1, -0.2, 0.0]),
    "V": np.array([[-0.39, -0.38, -0.34, 0.16], [-0.57, 0.22, 0.16, 0.22], [0.13, 0.53, 1.00, -0.10]]),
    "c": np.array([0.0, 0.1, -0.1, 0.2]),
}
```

1. **Forward and loss.** Unrolling 3 steps gives final state `h_last = [[0.237233, 0.084526, 0.275767], [0.026359, -0.304566, -0.245900]]` and mean cross-entropy `loss = 1.534243`.
2. **Two gradient paths at step `t = 1`.** Backpropagating from step `2` sends `dh_next` with L2 norm `0.236433` into step `1`, while step `1`'s own output head contributes `dh_out` with L2 norm `0.121593`. Adding them gives `dh_total` with L2 norm `0.304487` entering `rnn_step_backward`.
3. **Accumulated parameter gradients (verify in your scratchpad).** Summing over steps `t = 2, 1, 0` yields `grads["U"][0] = [-0.025731, -0.008243, 0.009039]` and `grads["E"][1] = [-0.221113, -0.062557]` (accumulating all three occurrences of token `1` across steps and batch rows).

## Constraints

- All floating-point computations run in `numpy.float64`; token and target arrays are integer indices cast to `int64`.
- Forward outputs, losses, and all gradients are checked against `torch.autograd` in float64 (`rtol = 1e-10`, `atol = 1e-10`) and against your `numeric_grad` (`tol = 1e-7`).
- Tests cover `T = 1` and `T > 1`, `B = 1` and `B > 1`, repeated tokens across batch and time, and both `dh_last = None` and non-zero `dh_last`.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Backpropagation Through Time is simply the chain rule on an unrolled computation graph with weight sharing, and every sequence model trained on chunks uses this exact structure. Passing `dh_last` explicitly lets you connect consecutive chunks when needed, while passing `dh_last = None` implements truncated BPTT by cutting the gradient flow at chunk boundaries.
