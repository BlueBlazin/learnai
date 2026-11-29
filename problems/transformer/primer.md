Every problem in this track builds a piece of a decoder-only transformer forward pass, from single-head causal attention up to matching a real checkpoint's logits. Five architectural invariants tie the whole module together.

## 1. The residual stream and pre-norm topology

The hidden state `x` of shape `(B, T, D)` flows straight down the residual highway from the embedding layer to the final norm. Each transformer block adds two sublayer updates to that unnormalized stream:

$$
h = x + r \cdot \operatorname{Attn}\big(\operatorname{RMSNorm}_1(x)\big), \qquad
y = h + r \cdot \operatorname{MLP}\big(\operatorname{RMSNorm}_2(h)\big),
$$

where $r = 1$ in Llama-style decoders and $r = 0.263$ in Granite.

![Each pre-norm block reads a normalized copy of the residual stream into Attention and SwiGLU, adds both updates back, then runs a final RMSNorm.](assets/pre-norm-block.svg)

- **Sublayers read normalized copies.** Each `RMSNorm` sits on the branch entering a sublayer, never on the residual path itself, so the stream stays unnormalized.
- **Sequential dependency inside a block.** The MLP reads `h` (after attention has been added), not the block input `x`.
- **One final norm before the head.** Because the stream accumulates raw additions across all `n_layers` blocks, a final `RMSNorm` runs once after the last block before projecting to vocabulary logits.

## 2. Attention tensor flow and head layouts

Multi-head attention transforms token vectors `(B, T, D)` into head-major slices so every head computes scaled dot-product attention in parallel:

| stage | shape | key rule |
|---|---|---|
| project Q, K, V | `(B, T, H * d)`, `(B, T, H_kv * d)` | linear weights are `(out, in)`, so multiply `u @ w.T` |
| split heads | `(B, H, T, d)`, `(B, H_kv, S, d)` | `reshape` last axis first, then swap axes 1 and 2 |
| scores | `(B, H, T, S)` | `q @ k^T` scaled by $1/\sqrt{d}$ (or config `attention_scale`) |
| mask and softmax | `(B, H, T, S)` | set disallowed logits to `-inf` *before* softmax on axis `-1` |
| mix and merge | `(B, H, T, d)` -> `(B, T, D)` | `attn @ v`, swap axes 1 and 2 back, `reshape`, then `@ w_o.T` |

> [!WARNING]
> Always mask future or padding positions with `-inf` *before* softmax. Zeroing probabilities after softmax leaves the remaining weights divided by a denominator that included forbidden keys, breaking causality and KV-cache equivalence.

## 3. Position and head-sharing geometry (RoPE and GQA)

Two geometric conventions live in inference code rather than checkpoint metadata, so mismatched implementations produce the right shapes and silent quality collapse.

- **RoPE pairing layout.** Rotary embeddings rotate 2D coordinate pairs of `Q` and `K` (never `V`) by angle $p\,\theta_i$. **Interleaved** RoPE (RoFormer, Meta Llama) pairs adjacent features `(2i, 2i + 1)`. **Half-split** RoPE (GPT-NeoX, Hugging Face Transformers, Granite) pairs `(i, i + d / 2)`. The two conventions compute different functions and are never interchangeable.

![Shifting both query and key by the same offset turns each pair by the same angle, keeping the attention score unchanged.](interactive:rope-shift)

- **GQA head grouping.** With `H` query heads and `H_kv` key/value heads ($G = H / H_{kv}$), query heads `0 .. G - 1` share KV head 0, `G .. 2G - 1` share KV head 1, and in general query head $h$ reads KV head $\lfloor h / G \rfloor$. Repeat each KV head consecutively (**interleave**, `[0, 0, 1, 1]`), never by **tiling** (`[0, 1, 0, 1]`):

| pattern for `[0, 1]` with $G = 2$ | PyTorch | JAX | MLX |
|---|---|---|---|
| interleave (`[0, 0, 1, 1]`, correct) | `t.repeat_interleave(2, dim=1)` | `jnp.repeat(t, 2, axis=1)` | `mx.repeat(t, 2, axis=1)` |
| tile (`[0, 1, 0, 1]`, wrong for GQA) | `t.repeat(1, 2, 1, 1)` | `jnp.tile(t, (1, 2, 1, 1))` | `mx.tile(t, (1, 2, 1, 1))` |

![Interleaving repeats each KV head for adjacent query heads so Q0 and Q1 share G0. Tiling crosses groups and pairs queries wrongly.](assets/gqa-heads.svg)

## 4. Gated MLPs and MoE routing

Modern decoders replace the classic two-matrix ReLU MLP with a three-matrix gated MLP or a sparse mixture of them:

- **SwiGLU.** Project into two width-$h$ branches, apply `silu` only to the gate branch, multiply elementwise by the linear up branch, and project down: `w_down (silu(w_gate x) * (w_up x))`. Checkpoints store these as separate `gate_proj` and `up_proj` weights or fused into one `(2h, D)` matrix (gate in the first half, up in the second half).
- **MoE routing.** Score all `E` experts per token (`x @ w_router.T`), apply softmax across experts, select the top-$k$ experts per token (breaking ties toward the smaller expert index via stable sorting), renormalize weights over only the chosen $k$ experts so they sum to 1, and sum their weighted SwiGLU outputs.

![The router scores all experts, selects the top-2 weights, and renormalizes them to sum to 1. Only active experts contribute to the output.](assets/moe-routing.svg)

## 5. Padded batch invariance and checkpoint conventions

A batched forward pass must give every real token the exact same logits it gets when run alone, regardless of batchmates or padding count.

- **Left-padded batching.** Left-padding aligns every row's final real token in column `T - 1`. Identify real tokens from sequence lengths (never by comparing against `pad_id`, which can appear as a real token), mask padding on the **key** axis, and subtract each row's pad count from column indices so every row's first real token starts at RoPE position `0`.
- **Weight layout and tied heads.** Every linear projection matrix in this track uses `(out, in)` layout (`u @ w.T`). Checkpoints with tied embeddings omit `lm_head.weight` and reuse `model.embed_tokens.weight`.
- **Model-specific config conventions.** Shapes alone do not identify a checkpoint's wiring or scaling constants. Always read these conventions from the model config:

| convention | Llama-style decoder | Granite 4.0 350M |
|---|---|---|
| RoPE pairing | interleaved `(2i, 2i + 1)` | half-split `(i, i + d / 2)` |
| attention scale | $1 / \sqrt{d}$ | `attention_scale` ($1 / d$) |
| residual scale | `1.0` | `residual_multiplier` (`0.263`) |
| SwiGLU weights | separate `gate_proj`, `up_proj` | fused `input_linear` (`gate` first, `up` second) |
| embedding / logits | unscaled | `embedding_multiplier` (`12.0`), `/ logits_scaling` (`4.0`) |
