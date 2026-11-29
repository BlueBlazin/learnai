Every problem in KV Cache and Attention Memory rests on five invariants that govern how transformer inference stores, indexes, and shares past attention states. Without a KV cache, generating $N$ tokens recomputes every earlier token on every step, turning total work into $O(N^2)$ token passes. Caching past keys and values drops decode work to $O(N)$ per step, while making cache layout, position tracking, and memory management the central systems problem.

## 1. Prefill vs. decode and rectangular masks

Autoregressive generation splits into two phases with different query counts, key counts, and attention masks:

| phase | queries (`T_new`) | cached + new keys (`S`) | mask shape | cost per step |
|---|---|---|---|---|
| **Prefill** | all $T_p$ prompt tokens | $T_p$ | `(T_p, T_p)` square causal | $O(T_p^2)$ attention |
| **Decode** | `1` new token | $T_{\text{cached}} + 1$ | `(1, S)` all visible | $O(S)$ attention |
| **Chunked / multi-token** | `T_new` new tokens | $T_{\text{cached}} + T_{\text{new}}$ | `(T_new, S)` shifted causal | $O(T_{\text{new}} \cdot S)$ |

- **Shifted causal rule:** When `T_new` tokens arrive after `S_past` cached tokens, new query `i` sits at absolute position `S_past + i` and attends to every key `j <= S_past + i`. When `T_new = 1`, that single row allows every key, so decode-only tests hide broken causal masks for multi-token chunks.
- **Stop before the final forward pass:** Prefill over $P$ prompt tokens already produces logits for the first generated token. Generating $g$ tokens therefore requires $g$ forward calls and $P + g - 1$ processed tokens, because the final generated token is never fed back into the model.

![Prefill runs a square causal grid and populates the cache, while each decode step rotates one query at `pos = 4` and reads cached keys.](assets/prefill-vs-decode.svg)

## 2. Position offsets and cached RoPE

Rotary Position Embeddings (RoPE) encode relative distance $p_q - p_k$ through the dot product of rotated queries and keys. Because keys are rotated **once** when they enter the cache and stored already rotated, every new token must be rotated using its **absolute** position in the full sequence (as shown for `pos = 4` in Figure 1):

- If row `b` already holds `cache_len[b]` cached tokens at positions `0 .. cache_len[b] - 1`, its `T_new` new tokens receive absolute positions `cache_len[b] + 0 .. cache_len[b] + T_new - 1`.
- Never re-rotate cached keys after concatenation, and never restart new tokens at position `0`. Restarting at `0` keeps attention scores within the new chunk internally consistent while silently corrupting scores against every cached key.
- Values are never rotated.

## 3. Append vs. preallocated buffers across frameworks

Growing a cache by concatenating keys and values on every step is simple and immutable, so callers can branch from an earlier prefix safely. However, copying the entire history on every decode step moves $O(T^2)$ memory traffic across a generation and changes tensor shapes on every call. Preallocating fixed `(B, H, max_len, d)` buffers and writing into `[..., pos:pos+n, :]` keeps each single-token write $O(1)$ and preserves static shapes.

| operation | PyTorch | JAX | MLX |
|---|---|---|---|
| append (immutable) | `torch.cat((a, b), dim=d)` | `jnp.concatenate((a, b), axis=d)` | `mx.concatenate((a, b), axis=d)` |
| slice write into buffer | `buf[:, :, s:e] = src` | `buf.at[:, :, s:e].set(src)` | `buf[:, :, s:e] = src` |
| dynamic-offset update | slice assignment | `jax.lax.dynamic_update_slice` | slice assignment |
| active prefix read | `buf[:, :, :length]` | `buf[:, :, :length]` (or mask) | `buf[:, :, :length]` |

> [!WARNING]
> Unused tail slots in a preallocated buffer are never harmless. Zero keys still receive softmax weight $e^0 = 1$, and reused buffers can hold stale tokens or `NaN`. Always slice to `[:length]` before attention or mask slots `>= length` with `-inf` via `where` / `masked_fill`.

Two framework rules show up across the track:
- **Immutability for branching:** Whenever a caller can reuse an earlier cache (beam search, prefix reuse, speculative decoding), never mutate the caller's tensors in place.
- **Static shapes in JAX:** JAX compiles operations per input shape. Growing a cache by one slot per step triggers recompilation on every token, so bucketed or fixed-capacity buffers with a validity mask keep decode fast.

## 4. Batched caching with variable lengths

Batching amortizes weight reads across `B` sequences, but sequences in a batch have different lengths and finish on different steps.

- **Per-row lengths and masks:** Each row `b` tracks its own `cache_len[b]` so RoPE positions (`cache_len[b] + i`) and attention masks exclude inactive slots. Padded or unused slots must never pollute real queries.
- **Early finish in static batches:** Once a row emits `eos_id` (included as its final token) or hits `max_new_tokens`, mark it finished and discard all later outputs for that row. Keep feeding filler (`eos_id`) so the batch stays rectangular until every row finishes.
- **GQA cache width:** Under grouped-query attention, store cached keys and values at `n_kv_heads` width and expand to `n_heads` only inside attention, reducing cache memory by `n_heads // n_kv_heads`.

## 5. Prefix reuse, paged blocks, and radix trees

At serving scale, KV cache memory limits concurrency and repeated prompt prefixes dominate prefill latency. Three mechanisms solve these problems at increasing levels of granularity:

| mechanism | granularity | core invariant | what it prevents |
|---|---|---|---|
| **Prefix reuse** | whole prompt prefix | cap reused length at $r = \min(m, P - 1)$ and truncate | missing logits on exact prompt hits and stale suffixes |
| **Paged KV blocks** | fixed `block_size` pages | token $i$ maps to `block_table[i // block_size]` slot `i % block_size` | contiguous-slab fragmentation; caps waste at $< 1$ block per sequence |
| **Radix prefix tree** | exact token runs on edges | split edges in place; lock root-to-node paths; LRU-evict unlocked leaves | block-boundary misses, dangling handles, and evicting active prefixes |

- **Prefix reuse:** Because a cache stores keys and values rather than logits, even an exact prompt match must leave at least the final prompt token uncached so one forward call produces next-token logits.
- **Paged allocators:** Decoupling logical positions from physical block IDs lets sequences grow incrementally from a shared free pool (Figure 2). Allocation must be atomic: verify enough free blocks exist before popping any.

![Logical sequence blocks map through `block_table = [3, 1]` to non-contiguous physical slots in the shared KV pool.](assets/paged-blocks.svg)

- **Radix trees:** Active requests increment lock counts from their matched node up to the root so eviction only removes unlocked leaves, oldest access first, while preserving node identity across edge splits (Figure 3).

![Active requests hold reference locks from leaf to root so LRU eviction removes only unreferenced leaves like `Old Q0`.](assets/radix-tree.svg)
