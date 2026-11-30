After this lesson your library can run one forward and backward pass of an LSTM cell in PyTorch's `[i, f, g, o]` gate layout, compute overflow-safe `sigmoid`, and repeat the 50-step gradient-norm experiment on the cell-state path to measure why an additive gated highway preserves gradients across time. This is the final lesson (the gated cell group) of `backprop-by-hand`.

## What is already in your file

From earlier lessons, your file has `numeric_grad`, `rel_error`, and `check_grad` (`gradient-checker`) for verifying your analytical derivatives in the scratchpad, plus `rnn_state_grad_norms` (`gradient-norms-and-clipping`), whose 50-step experiment this lesson reruns on an LSTM cell. The four functions here are self-contained and do not unpack any earlier lesson's cache.

Search the file for the comment line `# ---- lstm-step-backward ----`: all four stubs sit under it in one place.

## Mental model

**Overflow-safe `sigmoid`.** The logistic function $\sigma(x) = 1 / (1 + e^{-x})$ overflows float64 when $x = -1000$ because $e^{1000} = \infty$. Writing $z = e^{-|x|}$ keeps every exponent non-positive: return $1 / (1 + z)$ for $x \ge 0$ and $z / (1 + z)$ for $x < 0$. Both branches are algebraically identical to $\sigma(x)$ and never raise a `RuntimeWarning`.

**Forward pass in PyTorch's `[i, f, g, o]` order.** Given a batch of inputs `x` of shape `(B, D)`, previous hidden and cell states `h_prev` and `c_prev` of shape `(B, H)`, fused weight matrices `W_x` of shape `(D, 4*H)` and `W_h` of shape `(H, 4*H)`, and bias `b` of shape `(4*H,)`, one LSTM step computes all four gate pre-activations in a single projection and splits along `axis=1` into four `(B, H)` blocks:

$$
\text{gates} = x W_x + h_{\text{prev}} W_h + b = [a_i,\; a_f,\; a_g,\; a_o] .
$$

The three gates pass through `sigmoid` and the candidate state passes through `tanh`, updating the cell state additively and gating the hidden output:

$$
i = \sigma(a_i),\quad f = \sigma(a_f),\quad g = \tanh(a_g),\quad o = \sigma(a_o),
$$
$$
c_{\text{next}} = f \odot c_{\text{prev}} + i \odot g, \qquad h_{\text{next}} = o \odot \tanh(c_{\text{next}}) .
$$

![The LSTM cell updates c_next along an additive highway gated by f and i*g, while h_next reads out o times tanh(c_next).](assets/lstm-cell-highway.svg)

**Backward pass and the cell highway.** Upstream gradients `dh_next` and `dc_next` (both `(B, H)`) enter the cell. Because `c_next` feeds both the next cell state directly and `h_next` through `tanh(c_next)`, two paths merge into `dc_total`:

$$
do = dh_{\text{next}} \odot \tanh(c_{\text{next}}), \qquad
dc_{\text{total}} = dc_{\text{next}} + dh_{\text{next}} \odot o \odot \left(1 - \tanh^2(c_{\text{next}})\right) .
$$

From `dc_total`, the cell highway passes gradients directly back to `c_prev` by elementwise multiplication with `f`, with no matrix multiply and no saturating `tanh` derivative on that path:

$$
dc_{\text{prev}} = dc_{\text{total}} \odot f, \qquad
df = dc_{\text{total}} \odot c_{\text{prev}}, \qquad
di = dc_{\text{total}} \odot g, \qquad
dg = dc_{\text{total}} \odot i .
$$

Apply each gate's local derivative (`i * (1 - i)` for sigmoid gates, `1 - g**2` for the tanh candidate) to obtain `da_i`, `da_f`, `da_g`, and `da_o`, concatenate `[da_i, da_f, da_g, da_o]` along `axis=1` into `dgates` of shape `(B, 4*H)`, and differentiate the fused linear layer in one shot:

$$
dx = d\text{gates}\, W_x^\top, \quad
dh_{\text{prev}} = d\text{gates}\, W_h^\top, \quad
dW_x = x^\top d\text{gates}, \quad
dW_h = h_{\text{prev}}^\top d\text{gates}, \quad
db = \sum_{b=0}^{B-1} d\text{gates}_{b, :} .
$$

**The 50-step experiment.** Take $H = 32$, $D = 8$, $T = 50$, small Gaussian weights (`std = 0.02`), $dh_T = 0$, and unit-norm $dc_T$. Varying only the forget-gate bias block `b[H : 2*H]` in `lstm_state_grad_norms` produces:

| forget bias $b_f$ | $k = 0$ | $k = 1$ | $k = 10$ | $k = 25$ | $k = 50$ |
|---|---|---|---|---|---|
| `+5.0` ($f \approx 0.993$) | `1.0` | `0.993` | `0.953` | `0.995` | `1.25` |
| `0.0` ($f \approx 0.500$) | `1.0` | `0.499` | `1.07e-3` | `5.07e-8` | `3.65e-15` |
| `-5.0` ($f \approx 0.0067$) | `1.0` | `6.68e-3` | `1.09e-16` | `1.79e-38` | `1.50e-74` |

With $b_f = 0$, the cell gradient halves at every step ($0.5^{50} \approx 10^{-15}$). With positive $b_f = +5$, the forget gate stays open and the cell gradient remains order `1` after 50 steps, unlike the vanilla RNN's vanishing hidden state.

> [!CHECK Suppose a loss only touches the final hidden state $h_T$, so $dh_{\text{next}} \neq 0$ and $dc_{\text{next}} = 0$ at step $T$. What happens to $dc_{\text{prev}}$ if you write `dc_prev = dc_next * f` instead of `dc_total * f`?]
> `dc_prev` becomes all zeros, and every earlier step receives zero cell-state gradient from the loss on $h_T$. Because $h_T = o_T \odot \tanh(c_T)$ depends on $c_T$, the contribution from `dh_next` must be added into `dc_total` before multiplying by `f`.

## Specification

Write the bodies of the four stubs in the starter. Signatures are fixed, caches are opaque, and `lstm_step_backward` must never mutate its cache.

```python
def sigmoid(x): ...
def lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b): ...
def lstm_step_backward(dh_next, dc_next, cache): ...
def lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last): ...
```

### `sigmoid(x)`

- Convert `x` with `np.asarray(x, dtype=np.float64)` and return the elementwise logistic sigmoid as a float64 ndarray of the same shape (0-d array for scalar input), without overflow or `RuntimeWarning` for large positive or negative inputs (`±1000`).

### `lstm_step_forward(x, h_prev, c_prev, W_x, W_h, b)`

- Convert all six inputs to float64. Require `x` 2-D `(B, D)`, `h_prev` 2-D `(B, H)`, `c_prev` 2-D `(B, H)`, `W_x` 2-D `(D, 4*H)`, `W_h` 2-D `(H, 4*H)`, and `b` 1-D `(4*H,)`. Raise `ValueError` on any ndim or shape mismatch.
- Compute `gates = x @ W_x + h_prev @ W_h + b`, split along `axis=1` in `[i, f, g, o]` order, and return `(h_next, c_next, cache)` where `h_next` and `c_next` are float64 `(B, H)` arrays and `cache` is an opaque object for `lstm_step_backward`.

### `lstm_step_backward(dh_next, dc_next, cache)`

- Convert `dh_next` and `dc_next` to float64 and require both to have shape `(B, H)`, raising `ValueError` otherwise.
- Return `(dx, dh_prev, dc_prev, dW_x, dW_h, db)` as float64 arrays matching the shapes of `x`, `h_prev`, `c_prev`, `W_x`, `W_h`, and `b`. Calling `lstm_step_backward` repeatedly with the same `cache` must return exact results every time.

### `lstm_state_grad_norms(xs, h0, c0, W_x, W_h, b, dh_last, dc_last)`

- Convert all inputs to float64. Require `xs` to be non-empty 3-D `(B, T, D)` with `B >= 1` and `T >= 1`, `dh_last.shape == h0.shape`, `dc_last.shape == c0.shape`, and valid step shapes via `lstm_step_forward`. Raise `ValueError` on any mismatch.
- Unroll `lstm_step_forward` over `step = 0 .. T - 1` from `(h0, c0)`, then run `lstm_step_backward` from `T - 1` down to `0` starting from `(dh_last, dc_last)`.
- Return `(h_norms, c_norms)`, two float64 1-D arrays of shape `(T + 1,)` where `h_norms[k] = ||dh_{T-k}||_2` and `c_norms[k] = ||dc_{T-k}||_2` (`k = 0` is `(dh_last, dc_last)` and `k = T` is `(dh_0, dc_0)`).

## Example

Let `B = 1`, `D = 2`, `H = 2`:

```python
x = np.array([[0.5, -1.0]])
h_prev = np.array([[0.2, -0.4]])
c_prev = np.array([[0.6, -0.8]])
W_x = np.array([[0.4, -0.2, 0.5, 0.1, -0.3, 0.6, 0.2, -0.5],
                [-0.1, 0.3, -0.4, 0.2, 0.5, -0.2, -0.3, 0.4]])
W_h = np.array([[0.2, 0.1, -0.3, 0.4, 0.2, -0.1, 0.5, -0.2],
                [-0.5, 0.3, 0.2, -0.1, -0.4, 0.2, -0.2, 0.3]])
b = np.array([0.0, 0.1, 1.0, 1.0, 0.0, -0.1, 0.2, -0.2])
dh_next = np.array([[1.0, -0.5]])
dc_next = np.array([[0.3, 0.7]])
```

- Forward gates: `i = [[0.631812, 0.401312]]`, `f = [[0.819061, 0.725119]]`, `g = [[-0.421899, 0.291313]]`, `o = [[0.685680, 0.266980]]`.
- Forward states: `c_next = [[0.224876, -0.463188]]`, `h_next = [[0.151645, -0.115517]]`.
- Backward cell path: `dc_total = [[0.952142, 0.591501]]`, `dc_prev = [[0.779863, 0.428909]]`.
- Backward inputs and bias: `dx = [[-0.042404, 0.175472]]`, `dh_prev = [[0.014864, -0.065675]]`, `db = [-0.093447, 0.041400, 0.084664, -0.094319, 0.494496, 0.217232, 0.047665, 0.042338]`.

## Constraints

- All floating-point computations run in `numpy.float64`.
- `sigmoid` is checked against `torch.sigmoid` (`rtol = 1e-12`, `atol = 1e-12`) including `±1000` with warnings treated as errors.
- `lstm_step_forward`, `lstm_step_backward`, and `lstm_state_grad_norms` are checked against `torch.nn.LSTMCell` + `torch.autograd` (`rtol = 1e-10`, `atol = 1e-10`) and against `numeric_grad` (`tol = 1e-7`) for all six inputs.
- Do not import or reference any autodiff library (`torch`, `jax`, `mlx`, `autograd`, `tensorflow`).

## Why this matters

Replacing multiplicative state transitions with an additive cell highway controlled by a forget gate was the breakthrough that let recurrent networks carry gradients over dozens to hundreds of steps. The same design pattern, an additive residual path with learned multiplicative gates, recurs throughout modern sequence models from residual Transformers to gated state-space architectures.
