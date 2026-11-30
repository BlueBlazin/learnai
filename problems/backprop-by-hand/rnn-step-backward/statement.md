After this lesson your library can run forward and backward passes through a token embedding lookup table (with repeated token IDs accumulated correctly) and one recurrent tanh RNN step `h_next = tanh(E[tokens_t] @ W + h_prev @ U + b)`. This is the first lesson of the recurrence and diagnosis group; unrolled backpropagation through time in the next lesson calls `rnn_step_forward` and `rnn_step_backward` at every step.

## What is already in your file

From the checking and layers group, your file has `numeric_grad`, `rel_error`, `check_grad`, `tanh_forward`, `tanh_backward`, and the affine and softmax cross-entropy layers. This lesson's RNN step reuses `tanh_forward` and `tanh_backward`, and you can verify every gradient with `check_grad` before submitting.

Search the file for the comment line `# ---- rnn-step-backward ----`: all four stubs sit under it in one place.

## Mental model

An embedding lookup maps each integer token ID in `tokens` to the corresponding row of an embedding matrix $E$ of shape `(vocab, D)`, where `vocab` is the vocabulary size and `D` is the embedding width. For a 1-D batch `tokens` of shape `(B,)`, row $b$ of the output is $x_b = E[\text{tokens}[b]]$. More generally, `tokens` may have any shape `(*dims)`, producing output `x` of shape `(*dims, D)`.

On the backward pass, each upstream row `dx[idx]` contributes to row `tokens[idx]` of `dE`. When the same token ID appears more than once in `tokens`, that row of $E$ fed multiple outputs in parallel, so by the chain rule its gradient is the **sum** of all upstream rows pointing to it:

$$
dE_v = \sum_{\text{idx}:\; \text{tokens}[\text{idx}] = v} dx_{\text{idx}} .
$$

Unused vocabulary rows receive `0.0`. In NumPy, plain indexed addition `dE[tokens] += dx` is **wrong** when `tokens` contains duplicate indices: NumPy reads all indexed rows before writing, so repeated indices overwrite each other and keep only the last row's contribution. Use `np.add.at(dE, tokens, dx)`, which performs unbuffered in-place accumulation for every occurrence.

One recurrent RNN step takes token IDs `tokens_t` of shape `(B,)` and the previous hidden state `h_prev` of shape `(B, H)`, where `H` is the hidden width. Using embedding matrix `E` of shape `(vocab, D)`, input projection `W` of shape `(D, H)`, recurrent weight `U` of shape `(H, H)`, and bias `b` of shape `(H,)`, the forward pass computes:

$$
x = E[\text{tokens}_t], \qquad a = x W + h_{\text{prev}} U + b, \qquad h_{\text{next}} = \tanh(a) .
$$

Given the upstream gradient `dh_next` of shape `(B, H)`, the backward pass walks the step in reverse. First pass through `tanh` to get the pre-activation gradient $da = \text{dh\_next} \odot (1 - h_{\text{next}}^2)$. Because $a$ is a sum of three terms ($xW$, $h_{\text{prev}} U$, and $b$), the same $da$ flows into all three branches:

$$
db = \sum_{\text{axis}=0} da, \qquad dW = x^\top da, \qquad dU = h_{\text{prev}}^\top da,
$$

$$
dx = da\, W^\top, \qquad dE = \text{embedding\_backward}(dx), \qquad dh_{\text{prev}} = da\, U^\top .
$$

Watch the recurrent matrix gradient carefully: $a$ multiplies $h_{\text{prev}}$ by $U$, so $dU$ uses `h_prev.T @ da`, never `h_next.T @ da`.

![Forward embeds tokens, adds x@W, h_prev@U, and b, then applies tanh; backward reverses the graph and scatter-adds into dE.](assets/rnn-step-graph.svg)

> [!CHECK Suppose `E` has shape `(4, 2)`, `tokens = np.array([1, 0, 1])`, and `dx = np.array([[2.0, 1.0], [5.0, -1.0], [3.0, 4.0]])`. What does `dE = np.zeros((4, 2)); dE[tokens] += dx` put in row `dE[1]`, and what is the true gradient?]
> Plain `dE[tokens] += dx` puts `[3.0, 4.0]` in `dE[1]`, silently dropping `[2.0, 1.0]` from position 0 because NumPy buffers fancy-index writes. The true gradient sums both occurrences of token `1`: `[2.0, 1.0] + [3.0, 4.0] = [5.0, 5.0]`, which `np.add.at(dE, tokens, dx)` computes.

## Specification

Write the bodies of the four stubs in the starter. Signatures are fixed, caches are opaque, and backward functions must never mutate their cache.

```python
def embedding_forward(tokens, E): ...
def embedding_backward(dx, cache): ...
def rnn_step_forward(tokens_t, h_prev, E, W, U, b): ...
def rnn_step_backward(dh_next, cache): ...
```

### `embedding_forward(tokens, E)` and `embedding_backward(dx, cache)`

- Convert `E` to float64 and require `E.ndim == 2` with shape `(vocab, D)`. Raise `ValueError` otherwise.
- Convert `tokens` with `np.asarray(tokens)` and require an integer dtype (`np.issubdtype(t.dtype, np.integer)`, rejecting floats and booleans) before casting to `int64`. Any rank is allowed (0-d scalar, 1-D `(B,)`, 2-D `(B, T)`, or empty arrays such as shape `(0,)` or `(2, 0)`). When `tokens` is non-empty, require every entry to lie in `[0, vocab)`; raise `ValueError` on any violation.
- `embedding_forward` returns `(out, cache)` where `out` is a float64 array of shape `(*tokens.shape, D)`.
- `embedding_backward` converts `dx` to float64, requires `dx.shape == (*tokens.shape, D)` (raising `ValueError` otherwise), and returns float64 `dE` of shape `(vocab, D)` summing all contributions for repeated token IDs, with zeros on unused rows.

### `rnn_step_forward(tokens_t, h_prev, E, W, U, b)` and `rnn_step_backward(dh_next, cache)`

- Require `tokens_t` to be a 1-D integer array of shape `(B,)` with entries in `[0, vocab)`. Convert `h_prev`, `E`, `W`, `U`, and `b` to float64.
- Require `E` of shape `(vocab, D)`, `h_prev` of shape `(B, H)`, `W` of shape `(D, H)`, `U` of shape `(H, H)`, and `b` of shape `(H,)` (exact ranks and matching dimensions; do not allow broadcastable shapes like `b` of shape `(1,)`). Raise `ValueError` on any mismatch.
- `rnn_step_forward` returns `(h_next, cache)` where `h_next` is float64 of shape `(B, H)`.
- `rnn_step_backward` converts `dh_next` to float64, requires `dh_next.shape == (B, H)` (raising `ValueError` otherwise), and returns `(dh_prev, dE, dW, dU, db)` as float64 arrays matching the shapes of `h_prev`, `E`, `W`, `U`, and `b`.

## Example

Let `vocab = 4`, `D = 2`, `H = 3`, `B = 3` with repeated token ID `1` and unused token IDs `2` and `3`:

```python
E = np.array([[0.5, -0.5], [1.0, 0.5], [-0.5, 1.0], [0.2, -0.8]])
tokens_t = np.array([1, 0, 1])
h_prev = np.array([[0.2, -0.4, 0.1], [0.0, 0.5, -0.3], [-0.2, 0.1, 0.4]])
W = np.array([[0.5, -0.5, 1.0], [1.0, 0.5, -0.5]])
U = np.array([[0.4, -0.2, 0.1], [0.0, 0.5, -0.3], [-0.1, 0.3, 0.6]])
b = np.array([0.1, -0.2, 0.3])
dh_next = np.array([[1.0, -0.5, 0.25], [0.5, 1.0, -0.5], [-0.5, 0.25, 1.0]])
```

1. **Embedding lookup.** `x = E[tokens_t]` selects rows `1, 0, 1`: `[[1.0, 0.5], [0.5, -0.5], [1.0, 0.5]]`.
2. **Pre-activation and tanh.** `pre = x @ W + h_prev @ U + b` is `[[1.17, -0.66, 1.25], [-0.12, -0.54, 0.72], [0.98, -0.24, 1.24]]`, and `h_next = tanh(pre)` is:
   `[[0.824272, -0.578363, 0.848284], [-0.119427, -0.492988, 0.616909], [0.753066, -0.235496, 0.845456]]`.
3. **Through tanh.** `da = dh_next * (1 - h_next**2)` gives:
   `[[0.320575, -0.332748, 0.070104], [0.492869, 0.756963, -0.309711], [-0.216446, 0.236135, 0.285205]]`.
4. **Affine and recurrent gradients.** Summing `da` over axis 0 gives `db = [0.596998, 0.660350, 0.045597]`. The products `dW = x.T @ da`, `dU = h_prev.T @ da`, and `dh_prev = da @ U.T` give first rows `dW[0] = [0.350564, 0.281869, 0.200453]`, `dU[0] = [0.107404, -0.113777, -0.043020]`, and `dh_prev[0] = [0.201790, -0.187405, -0.089820]`.
5. **Embedding scatter-add.** `dx = da @ W.T` is `[[0.396765, 0.119150], [-0.441759, 1.026206], [0.058914, -0.240981]]`. Because token `1` appears at batch rows `0` and `2`, `dE[1] = dx[0] + dx[2] = [0.455680, -0.121831]`, `dE[0] = dx[1] = [-0.441759, 1.026206]`, and unused rows `dE[2]` and `dE[3]` are `[0.0, 0.0]`.

## Constraints

- All floating-point computations run in `numpy.float64`; token arrays are integer indices cast to `int64`.
- Forward outputs and gradients are checked against `torch.autograd` in float64 (`rtol = 1e-10`, `atol = 1e-10`) and against your `numeric_grad` (`tol = 1e-7`).
- Tests use distinct non-square shapes, repeated token IDs, unused vocabulary rows, and repeated backward calls on the same cache.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Every neural language model starts with an embedding table lookup, and every recurrent model applies one cell step repeatedly across time. The repeated-index accumulation trap in `embedding_backward` is the exact reason PyTorch, JAX, and NumPy expose dedicated scatter-add primitives (`index_add_`, `at[].add`, `np.add.at`) rather than ordinary indexed assignment.
