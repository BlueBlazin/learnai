## The idea

Shared-memory bank conflicts happen when a warp accesses a 2-D tile along a power-of-two stride (such as a column of a 32-word-wide tile), mapping every thread to the same bank. CUTLASS and CuTe eliminate these conflicts without adding padding bytes by permuting bits inside each tile with a single masked XOR:

1. **Bitfield geometry (`swizzle`).** `Swizzle<B, M, S>` keeps bits `[0, M - 1]` fixed so every $2^M$-unit vector atom stays contiguous and aligned. It extracts the $B$ bits at `[M + S, M + S + B - 1]` (typically low row bits), shifts them right by $S$ into `[M, M + B - 1]` (typically column-bank or vector-slot bits), and XORs them in place.
2. **Self-inverse bijection (`unswizzle`).** When $S \ge B$, the source bitfield `[M + S, M + S + B - 1]` and destination bitfield `[M, M + B - 1]` are completely disjoint. Applying `swizzle` leaves the source bits untouched, so applying `swizzle` a second time XORs the exact same bit pattern again and restores the original offset. Because every offset in $[0, 2^{M+S+B})$ maps uniquely inside the same range, the swizzle uses **zero padding bytes**.
3. **Scalar vs. 16-byte vector tiles (`verify_tile_swizzle`).**
   - On a 32x32 `f32` tile, `Swizzle<5, 0, 5>` computes `col_phys = col ^ row`. Fixing `row` or fixing `col` yields a bijection over `0..31`, giving `(1, 1)` bank ways with 0 padding words.
   - On a 128-byte-row tile (32 words = eight 16-byte `vec4` atoms per row), `Swizzle<3, 2, 3>` in words (identical to CUTLASS SW128 `Swizzle<3, 4, 3>` in bytes) preserves the 4-word / 16-byte atom bits and XORs `row[2:0]` into `vec_idx = col[4:2]`, giving `(1, 1)` bank ways across 8-row tiles while keeping every `vec4` load 16-byte aligned.

## Reference solution (Python)

```python
from learnai.kit.gpumodel import BankConflictAnalyzer


def _validate_swizzle_params(b_bits: int, m_base: int, s_shift: int) -> None:
    if b_bits < 0 or m_base < 0 or s_shift < b_bits:
        raise ValueError(f"invalid Swizzle<{b_bits}, {m_base}, {s_shift}>")


def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    _validate_swizzle_params(b_bits, m_base, s_shift)
    mask = ((1 << b_bits) - 1) << (m_base + s_shift)
    return offset ^ ((offset & mask) >> s_shift)


def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    return swizzle(phys_offset, b_bits, m_base, s_shift)


def swizzle_2d_word(
    row: int, col: int, row_stride: int, b_bits: int, m_base: int, s_shift: int
) -> int:
    if row < 0 or row_stride < 1 or col < 0 or col >= row_stride:
        raise ValueError("invalid 2-D coordinate")
    return swizzle(row * row_stride + col, b_bits, m_base, s_shift)


def verify_tile_swizzle(
    rows: int, cols: int, b_bits: int, m_base: int, s_shift: int
) -> tuple[int, int]:
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    _validate_swizzle_params(b_bits, m_base, s_shift)
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)
    max_row = max(
        analyzer.analyze_word_indices(
            [swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for c in range(start, min(start + 32, cols))]
        ).ways
        for r in range(rows)
        for start in range(0, cols, 32)
    )
    max_col = max(
        analyzer.analyze_word_indices(
            [swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for r in range(start, min(start + 32, rows))]
        ).ways
        for c in range(cols)
        for start in range(0, rows, 32)
    )
    return (max_row, max_col)
```

## Common mistakes

- **Returning `offset` unchanged.** Leaves 32-way column bank conflicts on 32x32 tiles and fails the bank-conflict cost checks.
- **Shifting the mask by `s_shift` instead of `m_base + s_shift`.** Passes when `m_base == 0` (`Swizzle<5, 0, 5>`), but corrupts the low `m_base` bits when `m_base > 0`, breaking 16-byte `vec4` alignment on SW128.
- **Using `+1` column padding (`row * (row_stride + 1) + col`).** Eliminates bank conflicts on 32x32 tiles, but allocates 32 extra padding words and fails the `padding_words <= 0` cost check.
- **Using bitwise OR (`|`) instead of XOR (`^`).** Collapses multiple logical offsets onto the same physical address, breaking bijectivity and involution.
- **Shifting left inside `unswizzle`.** `swizzle` is already self-inverse for `s_shift >= b_bits`; shifting left corrupts higher bits instead of inverting the XOR.
- **Only analyzing rows in `verify_tile_swizzle`.** Returns `(1, 1)` even for unswizzled tiles that actually suffer 32-way column bank conflicts.

## Complexity

`swizzle`, `unswizzle`, and `swizzle_2d_word` execute in $O(1)$ time (three bitwise integer instructions on a GPU). `verify_tile_swizzle` visits each element of the `(rows, cols)` tile twice, running in $O(\text{rows} \cdot \text{cols})$ time and $O(\max(\text{rows}, \text{cols}))$ space.

## In the wild

NVIDIA CUTLASS 3.x and CuTe implement this exact formula in `cute::Swizzle<B, M, S>` (`include/cute/swizzle.hpp`), and Hopper's Tensor Memory Accelerator (TMA) hardware natively supports `CU_TENSOR_MAP_SWIZZLE_32B` (`Swizzle<1, 4, 3>`), `SWIZZLE_64B` (`Swizzle<2, 4, 3>`), and `SWIZZLE_128B` (`Swizzle<3, 4, 3>`) directly in silicon as tiles stream from HBM into shared memory.
