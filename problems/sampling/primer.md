Sampling turns raw model logits of shape `(B, V)` into next-token IDs and clean streaming text. Getting each filter right in isolation is straightforward, but production decoding chains fail silently on stage ordering, tie-breaking, negative logits, float32 cumulative sums, and split stop strings. Every problem in this module builds on five invariants.

## 1. Logit-space vs. probability-space stages

A decoding pipeline mixes operations on raw logits with operations on softmax probabilities. Masked tokens carry `-inf` in logit space so `softmax` assigns them exact probability `0` and renormalizes over the remaining finite entries.

| stage | space | masking rule | effect of ordering |
|---|---|---|---|
| penalties (`repetition`, `frequency`, `presence`) | logit | leave `-inf` unchanged | alters token rankings before any truncation |
| `top-k` | logit (rank) | set dropped logits to `-inf` | caps candidate count before probability normalization |
| `top-p`, `min-p` | probability (`softmax`) | mask dropped tokens or zero and renormalize | depends on probabilities renormalized over prior survivors |
| `temperature` | logit ($x / T$, greedy at $T = 0$) | keep `-inf` as `-inf` | reshapes surviving gaps without adding or dropping tokens |

Stage order is not commutative. Running `temperature` after `top-p` and `min-p` reshapes only tokens that survived the unscaled distribution. Dividing by a high temperature first flattens the distribution and pulls low-probability tail tokens into the nucleus (Figure 1). When $T = 0$, greedy decoding never divides by zero; it replaces the row with `0` at the lowest-index `argmax` and `-inf` everywhere else so softmax becomes exact one-hot.

![Changing temperature, top-k, top-p, and stage order changes which tokens survive and their final probabilities.](interactive:sampler-order)

## 2. Sort, decide, unsort, and tie-breaking

Rank-based filters (`top-k` and `top-p`) follow one vectorized pattern along the vocabulary axis: sort each row descending, compute a keep decision in rank order, and scatter the mask back to vocabulary order (Figure 2).

![Sort descending, test whether the exclusive cumulative sum stays below $p = 0.6$, and scatter the keep mask back to vocabulary indices.](assets/sort-decide-unsort.svg)

| operation | PyTorch | JAX | MLX |
|---|---|---|---|
| stable descending indices | `argsort(x, dim=-1, descending=True, stable=True)` | `argsort(-x, axis=-1)` | `argsort(-x, axis=-1)` |
| gather sorted values | `sort(..., descending=True, stable=True)` | `take_along_axis(x, idx, axis=-1)` | `take_along_axis(x, idx, axis=-1)` |
| scatter back to vocab | `zeros_like(x).scatter(-1, idx, src)` | `zeros_like(x).at[rows, idx].set(src)` | `put_along_axis(zeros_like(x), idx, src, axis=-1)` |
| invert permutation to ranks | `argsort(idx, dim=-1)` | `argsort(idx, axis=-1)` | `argsort(idx, axis=-1)` |

- **Deterministic tie-breaking:** Equal values must rank by lowest token index. PyTorch requires `stable=True`. JAX and MLX `argsort` is stable ascending, so negating `x` gives stable descending order while sending `-inf` (negated to `+inf`) to the end.
- **Exclusive cumsum for `top-p`:** Keep rank $r$ when the cumulative probability *strictly before* it is below $p$, computed via `cumsum(sorted_p) - sorted_p < p` (or exclusive cumsum). Rank 0 always has `0 < p` and survives, and the boundary token whose mass crosses $p$ is kept.
- **Unsorting back to vocabulary order:** Scatter rank-ordered outputs back to `order`, or invert the permutation with a second `argsort(order)` to obtain each token's unique rank `0 .. V - 1`.

## 3. Sign-aware logit penalties

Repetition penalty ($r > 1$) pushes every seen token toward lower probability, which depends on the sign of its logit:

| logit sign | update for seen token | why |
|---|---|---|
| $x > 0$ | $x / r$ | shrinks positive score toward zero |
| $x \le 0$ | $x \cdot r$ | pushes negative score further below zero |

> [!WARNING]
> Dividing a negative logit by $r > 1$ moves it closer to zero (for example, `-2.0 / 1.25 = -1.6`), making the repeated token *more* likely instead of less.

Build per-row membership masks with a vectorized boolean scatter so repeated occurrences in history collapse to a single penalty and `pad_id` entries write `False`. Masked `-inf` entries stay `-inf` under finite $r > 0$.

## 4. Deterministic inverse-CDF and Gumbel-max sampling

To keep outputs reproducible and comparable across frameworks, randomness is passed in as caller-supplied uniform numbers $u \in [0, 1)$ rather than drawn from a framework RNG. Figure 3 shows how a single draw $u$ selects a token on the partitioned unit interval.

![Partitioning $[0, 1]$ by token probabilities maps $u = 0.52$ into `t1`, where one cumulative cut sits at or below $u$.](assets/inverse-cdf.svg)

- **Inverse-CDF sampling:** Compute cumulative sums $c_k = \sum_{i \le k} \pi_i$ along the vocabulary axis and pick the first index with $c_k > u \cdot c_{V-1}$. Because $c$ is non-decreasing, this equals counting entries with $c_k \le u \cdot c_{V-1}$.
- **Float32 total drift:** Renormalized float32 probabilities often sum to `0.9999` or `1.0001`. Scaling $u$ by the row total $c_{V-1}$ guarantees $u \cdot c_{V-1} < c_{V-1}$ for every $u < 1$, preventing both out-of-range index `V` and fallback to a zero-probability token at $V - 1$ (which naive clamping to $V - 1$ can emit).
- **Gumbel-max counterpart:** In logit space, adding Gumbel noise $g_v = -\log(-\log u_v)$ and taking $\arg\max_v (\ell_v + g_v)$ draws from $\operatorname{softmax}(\ell)$ without computing `exp` or cumulative sums.

## 5. Stop sequences and prefix buffering

Multi-character stop strings (such as `"\nUser:"`) frequently span multiple tokens or begin mid-token, so checking token IDs or single pieces misses them. A streaming stop filter maintains a small holdback buffer of trailing unemitted characters:

1. **Match selection:** Append the new piece to the buffer. If any stop string occurs in the buffer, choose the match with the **smallest end index** (breaking ties by smallest start index), emit everything before its start, and stop immediately.
2. **Minimal holdback:** If no complete match exists, find the longest suffix of the buffer that is a **proper prefix** of some stop string. Hold back only those characters and emit the prefix before them so ordinary text streams without unnecessary delay.
3. **End-of-stream flush:** If generation finishes (EOS or token limit) without triggering a stop string, emit the remaining held-back characters so no trailing text is lost.
