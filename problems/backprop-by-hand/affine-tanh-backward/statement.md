After this lesson your library can run forward and backward passes for a batched affine projection `x @ W + b`, elementwise `tanh`, and their composition `h = tanh(x @ W + b)`. This is the second lesson of the checking and layers group, and it establishes the forward/cache/backward pattern used by every layer that follows.

## What is already in your file

From the previous lesson, your file has `numeric_grad`, `rel_error`, and `check_grad`. Run `check_grad` on your backward passes in the scratchpad before submitting.

Search the file for the comment line `# ---- affine-tanh-backward ----`: all six stubs sit under it in one place.

## Mental model

Consider a batched affine layer with input $x$ of shape $(B, D)$, weight matrix $W$ of shape $(D, H)$, and bias vector $b$ of shape $(H,)$, where $B$ is the batch size, $D$ is the input width, and $H$ is the output width. Its output $y$ of shape $(B, H)$ has entry:

$$
y_{b, h} = \sum_{d=0}^{D-1} x_{b, d} W_{d, h} + b_h .
$$

Suppose some downstream scalar loss $L$ passes back the upstream gradient $\text{dout}$ of shape $(B, H)$, whose entry is $\text{dout}_{b, h} = \partial L / \partial y_{b, h}$. To derive the local gradients without guessing transposes, work from **numbers**, to **indices**, to **matrix form**.

- **Numbers.** Look at a single weight $W_{0, 1}$ in a 2-row batch. Row 0 multiplies $W_{0, 1}$ by $x_{0, 0} = 1.0$ and adds it to $y_{0, 1}$ (upstream gradient $\text{dout}_{0, 1} = -0.5$). Row 1 multiplies $W_{0, 1}$ by $x_{1, 0} = 0.0$ and adds it to $y_{1, 1}$ (upstream gradient $\text{dout}_{1, 1} = 2.0$). Because $W_{0, 1}$ feeds both rows in parallel, its total derivative is the sum $1.0 \cdot (-0.5) + 0.0 \cdot 2.0 = -0.5$.
- **Indices.** Applying the chain rule to every entry gives:

$$
dW_{d, h} = \sum_{b=0}^{B-1} x_{b, d}\, \text{dout}_{b, h}, \qquad
dx_{b, d} = \sum_{h=0}^{H-1} \text{dout}_{b, h}\, W_{d, h}, \qquad
db_h = \sum_{b=0}^{B-1} \text{dout}_{b, h} .
$$

- **Matrix form.** Recognizing each sum as a matrix product (and checking shapes $(D, B)(B, H) \to (D, H)$ and $(B, H)(H, D) \to (B, D)$):

$$
dx = \text{dout} \, W^\top, \qquad dW = x^\top \, \text{dout}, \qquad db = \sum_{\text{axis}=0} \text{dout} .
$$

For `tanh`, the forward map $h = \tanh(a)$ acts element by element. Its derivative is $\tanh'(a) = 1 - \tanh(a)^2 = 1 - h^2$, so the backward map is:

$$
da = \text{dout} \odot (1 - h^2) .
$$

Caching the forward output $h$ lets `tanh_backward` compute $1 - h^2$ directly without calling `np.tanh` again. Notice that when $|a|$ is large, $h$ approaches $\pm 1$, so $1 - h^2$ approaches `0` and the gradient saturates.

When you compose `affine` and `tanh`, the forward pass flows left to right and saves both caches; the backward pass flows right to left, applying `tanh_backward` first and feeding its output `dpre` into `affine_backward`.

![Forward runs affine then tanh with opaque caches; backward reverses the order to produce dx, dW, and db.](assets/affine-tanh-graph.svg)

> [!CHECK A batch of 3 examples feeds into `y = x @ W + b` where `b` has shape `(5,)`. If every entry of the upstream gradient `dout` is `1.0`, what is `db`?]
> `[3.0, 3.0, 3.0, 3.0, 3.0]`. Because `b` is broadcast across all 3 rows of the batch, nudging `b[h]` by $\delta$ shifts all 3 outputs $y_{0,h}, y_{1,h}, y_{2,h}$ by $\delta$. Summing over the batch axis gives `3.0` per entry, not the average `1.0`.

## Specification

Write the bodies of the six stubs in the starter. The signatures are fixed. Caches are opaque: tests only pass a cache returned by `*_forward` to its matching `*_backward` and never inspect what you store inside it. None of the backward functions may mutate its cache.

```python
def affine_forward(x, W, b): ...
def affine_backward(dout, cache): ...
def tanh_forward(x): ...
def tanh_backward(dout, cache): ...
def affine_tanh_forward(x, W, b): ...
def affine_tanh_backward(dh, cache): ...
```

### `affine_forward(x, W, b)` and `affine_backward(dout, cache)`

- Convert `x`, `W`, `b`, and `dout` to float64 arrays.
- `affine_forward` requires `x` of shape `(B, D)` (`ndim == 2`), `W` of shape `(D, H)` (`ndim == 2`), and `b` of shape `(H,)` (`ndim == 1`), with `x.shape[1] == W.shape[0]` and `W.shape[1] == b.shape[0]`. Raise `ValueError` on any rank or dimension mismatch (do not allow `b` of shape `(1,)` to broadcast silently).
- `affine_forward` returns `(out, cache)` where `out = x @ W + b` is a float64 array of shape `(B, H)`.
- `affine_backward` requires `dout.shape == (B, H)`, raising `ValueError` otherwise. It returns `(dx, dW, db)` as float64 arrays with shapes `(B, D)`, `(D, H)`, and `(H,)`.

### `tanh_forward(x)` and `tanh_backward(dout, cache)`

- `tanh_forward` converts `x` (any rank, including 0-d, 1-d, 2-d, and 3-d) to float64 and returns `(out, cache)` where `out = np.tanh(x)` has shape `x.shape` and dtype float64.
- `tanh_backward` converts `dout` to float64, requires `dout.shape == out.shape` (raising `ValueError` on any mismatch, including broadcastable shapes), and returns `dx` as a float64 array of shape `dout.shape`.

### `affine_tanh_forward(x, W, b)` and `affine_tanh_backward(dh, cache)`

- `affine_tanh_forward` computes `h = tanh(x @ W + b)` with the same shape validation as `affine_forward`, returning `(h, cache)` where `h` is float64 of shape `(B, H)`.
- `affine_tanh_backward` validates `dh.shape == (B, H)` (raising `ValueError` otherwise) and returns `(dx, dW, db)` as float64 arrays matching `x`, `W`, and `b`.

## Example

Let `B = 2`, `D = 3`, `H = 4` (distinct sizes on every axis so transpose bugs cannot hide):

```python
x = np.array([[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]])
W = np.array([[0.5, -0.5, 1.0, 0.0], [1.0, 0.0, -0.5, 0.5], [-1.0, 2.0, 0.0, -1.0]])
b = np.array([0.25, -0.5, 0.0, 0.5])
dh = np.array([[1.0, -0.5, 0.0, 2.0], [0.5, 2.0, -1.0, 0.0]])
```

1. **Affine forward.** `pre = x @ W + b` gives `[[-0.75, 0.0, 1.5, -0.5], [2.75, -1.5, -1.0, 2.0]]`.
2. **Tanh forward.** `h = tanh(pre)` gives `[[-0.635149, 0.0, 0.905148, -0.462117], [0.991860, -0.905148, -0.761594, 0.964028]]`.
3. **Tanh backward.** Multiplying `dh` by `1 - h**2` gives:
   `dpre = [[0.596586, -0.5, 0.0, 1.572895], [0.008107, 0.361413, -0.419974, 0.0]]`.
   Notice `pre[0, 1] = 0.0` passes `-0.5` through unchanged, while `pre[1, 0] = 2.75` saturates `tanh` and shrinks `0.5` down to `0.008107`.
4. **Affine backward (finish by hand).** Sum `dpre` down axis 0 to get `db = [0.604693, -0.138587, -0.419974, 1.572895]`. Compute `dx = dpre @ W.T` and `dW = x.T @ dpre` yourself and verify that `dx[0, 0] = 0.548293` and `dW[0, 0] = 0.596586`.

## Constraints

- All computations run in `numpy.float64`.
- Forward outputs and gradients are checked against `torch.autograd` in float64 (`rtol = 1e-10`, `atol = 1e-10`) and against central finite differences (`tol = 1e-7`).
- Tests use non-square shapes and size-1 axes on every dimension.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Every recurrent step in an RNN computes a linear combination of inputs and previous hidden state followed by `tanh`, and every MLP block chains affine projections with elementwise nonlinearities. Caching the forward output `h` instead of recomputing `tanh` during backward is the same time-versus-memory decision real autograd engines make for `tanh`, `sigmoid`, and `exp`.
