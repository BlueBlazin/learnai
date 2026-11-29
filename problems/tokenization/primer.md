Every problem in Tokenization sits on the boundary between human text and model token IDs. Unlike bugs that raise exceptions, tokenizer mismatches still round-trip back to the original string while silently feeding the model token IDs it never saw during training. Five structural invariants hold the entire pipeline together.

## 1. Byte-level BPE and merge rank priority

Byte-level BPE starts from raw UTF-8 bytes (`0..255`), so no input character can ever produce an out-of-vocabulary unknown token. Encoding applies merges strictly by **merge rank** (table order, lowest index first), never by position in the string or local frequency.

- **Pre-tokenization boundaries first:** Real tokenizers split text into word-like chunks with a regex before running BPE. Merges never cross a chunk boundary, which prevents common punctuation or whitespace from fusing arbitrarily across words.
- **Rank beats position:** Inside each chunk, find all currently adjacent pairs that exist in the merge table, pick the one with the lowest rank, and replace every non-overlapping occurrence left to right (`a a a` becomes `[aa] a`). Repeat until no adjacent pair is in the table.
- **Why greedy left-to-right scanning fails:** Merging the earliest matching pair in the string instead of the lowest-ranked pair produces a different tokenization tree. Both decode to the same text, so the bug is invisible unless you compare exact token IDs.

## 2. Special tokens and atomic splitting

Control markers such as `<|im_start|>`, `<|im_end|>`, or `<think>` must be cut out of the text **before** pre-tokenization and BPE run. Otherwise, BPE splits them into ordinary characters (`<`, `|`, `im`, ...) and never emits the control ID.

- **Leftmost, then longest:** Scan left to right across all registered special (or added) tokens. At the earliest matching index, the longest matching string wins regardless of dictionary order.
- **Keep ordinary runs intact:** Pass each maximal stretch of ordinary text between specials to BPE in a single call. Splitting a run artificially breaks BPE merges across the cut.
- **Provenance prevents prompt injection:** Template-emitted control markers are encoded as special tokens; untrusted user text must be encoded with special matching disabled (`none_as_text` or strict rejection) so a user typing `<|im_end|>` cannot close their own turn.

![Special tokens are cut out atomically before BPE runs. Inside each ordinary run, merges fire in table rank order rather than left to right.](assets/bpe-and-special.svg)

## 3. UTF-8 byte structure and incomplete boundaries

A single Unicode character encodes to 1 to 4 UTF-8 bytes. The lead byte fixes the total byte length, and every following byte is a continuation byte matching `10xxxxxx` (`0x80..0xBF`, tested with `(b & 0xC0) == 0x80`):

| lead byte | total bytes | valid second byte | notes |
|---|---|---|---|
| `0x00..0x7F` | 1 | none | ASCII |
| `0xC2..0xDF` | 2 | `0x80..0xBF` | `0xC0`, `0xC1` are illegal overlong leads |
| `0xE0..0xEF` | 3 | `0xA0..0xBF` for `E0`, `0x80..0x9F` for `ED`, else `0x80..0xBF` | excludes overlongs and UTF-16 surrogates |
| `0xF0..0xF4` | 4 | `0x90..0xBF` for `F0`, `0x80..0x8F` for `F4`, else `0x80..0xBF` | excludes overlongs and codes above U+10FFFF |

Because byte-level tokens split multi-byte characters freely (an emoji often arrives across two or three tokens), a streaming decoder holds back only a **valid pending suffix** of at most 3 bytes at the end of the buffer.

> [!WARNING]
> Never hold back genuinely invalid bytes (such as `0xFF`, a stray continuation byte `0x80`, or `E0 80`). No future byte can repair them, so waiting stalls the stream instead of emitting U+FFFD (`\ufffd`) immediately.

## 4. Streaming detokenization and whitespace encodings

Decoding tokens one by one breaks split multi-byte characters into U+FFFD replacement characters, while re-decoding the entire output prefix on every step costs $O(K^2)$ work over a $K$-token stream. Keeping an immutable pending byte buffer of at most 3 bytes makes each step $O(1)$ per token and matches whole-sequence decoding exactly once flushed.

![Each UTF-8 lead byte fixes the total byte count. When a 4-byte character splits across tokens, the decoder buffers pending bytes until complete.](assets/utf8-stream.svg)

Real vocabularies also encode spaces and control bytes as visible Unicode characters so every vocabulary entry is a clean printable string:

| convention | space marker | mechanism |
|---|---|---|
| GPT-2 / ByteLevel BPE | `Ġ` (U+0120) | bijective 256-entry table mapping printable bytes to themselves and the remaining 68 bytes (`0x00..0x20`, `0x7F..0xA0`, `0xAD`) to U+0100..U+0143 |
| SentencePiece | `▁` (U+2581) | replaces ASCII space with `▁` (often prepending a dummy prefix space) and strips/restores spaces on decode |

## 5. Chat templates and `tokenizer.json` structure

Chat models are trained on exact role delimiters, newlines, optional BOS tokens, and an open assistant header (`add_generation_prompt`) that tells the model to begin replying. Dropping one newline or emitting a duplicate BOS quietly degrades output quality.

Production tokenizers serialize every pipeline stage inside one `tokenizer.json` file:

| JSON section | role in the pipeline |
|---|---|
| `added_tokens` | atomic strings (`content`, `id`, `special`) matched before pre-tokenization (including non-special added tokens) |
| `normalizer` | optional text normalization (Unicode NFC/NFKC, lowercasing) applied before splitting |
| `pre_tokenizer` | regex word splitter plus `ByteLevel` byte-to-character mapping |
| `model.merges` | ordered list of `[left, right]` pairs whose list index is the BPE merge rank |
| `model.vocab` | mapping from final token strings to arbitrary integer IDs (never assume `id == 256 + rank`) |
