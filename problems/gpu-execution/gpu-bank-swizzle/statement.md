Implement the CUTLASS/CuTe XOR bank-swizzle map (`swizzle`, `unswizzle`, `swizzle_2d_word`) and a tile bank-conflict verifier (`verify_tile_swizzle`) that eliminates shared-memory bank conflicts on 2-D tiles with zero padding bytes while preserving vector atom alignment.

## Specification

```python
def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int: ...

def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int: ...

def swizzle_2d_word(
    row: int,
    col: int,
    row_stride: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> int: ...

def verify_tile_swizzle(
    rows: int,
    cols: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> tuple[int, int]: ...
```

### 1. `swizzle(offset, b_bits, m_base, s_shift)`

Compute the CUTLASS/CuTe bit-level layout map $\text{Swizzle}\langle B, M, S \rangle$ on a non-negative integer `offset` (in words or bytes):

$$\text{mask} = \big((1 \ll B) - 1\big) \ll (M + S),$$

$$\text{swizzle}(\text{offset}) = \text{offset} \oplus \big((\text{offset} \ \& \ \text{mask}) \gg S\big),$$

where $B = \text{b\_bits}$ is the width of the XOR bitfield, $M = \text{m\_base}$ is the number of low-order bits kept unchanged (preserving $2^M$-unit atom alignment), and $S = \text{s\_shift}$ is the right-shift distance from the source bitfield $[M + S,\; M + S + B - 1]$ to the destination bitfield $[M,\; M + B - 1]$.

Validate `offset >= 0`, `b_bits >= 0`, `m_base >= 0`, and `s_shift >= b_bits` (so the source and destination bitfields are disjoint), raising `ValueError` otherwise.

### 2. `unswizzle(phys_offset, b_bits, m_base, s_shift)`

Map a swizzled physical offset back to its original logical offset with the same parameter validation as `swizzle`. Because `s_shift >= b_bits` keeps the source and destination bitfields disjoint, `swizzle` is an **involution**: applying it twice returns the original offset.

### 3. `swizzle_2d_word(row, col, row_stride, b_bits, m_base, s_shift)`

Convert a 2-D tile coordinate `(row, col)` (in 4-byte shared-memory words) with row stride `row_stride` into its linear offset `linear = row * row_stride + col`, then return `swizzle(linear, b_bits, m_base, s_shift)`.

Raise `ValueError` if `row < 0`, `row_stride < 1`, `col < 0`, `col >= row_stride`, or if the swizzle parameters are invalid.

### 4. `verify_tile_swizzle(rows, cols, b_bits, m_base, s_shift)`

Measure the worst-case shared-memory bank conflicts for a `(rows, cols)` tile of 4-byte words (`row_stride = cols`) using `BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)`:

- Raise `ValueError` if `rows < 1`, `cols < 1`, or if the swizzle parameters are invalid.
- For every row `r` in `0..rows - 1`, form the row's physical word indices `[swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for c in range(cols)]`, slice them into consecutive 32-thread warps (`0:32`, `32:64`, ...), and record the maximum `.ways` across all row warps as `max_row_ways`.
- For every column `c` in `0..cols - 1`, form the column's physical word indices `[swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for r in range(rows)]`, slice them into consecutive 32-thread warps, and record the maximum `.ways` across all column warps as `max_col_ways`.
- Return `(max_row_ways, max_col_ways)`.

## Mental model

In `gpu-shared-transpose`, adding `+1` column of padding (`tile[32][33]`) eliminated 32-way column bank conflicts, but broke power-of-two tile sizes and ruined 16-byte (`vec4` / Tensor Core `ldmatrix` / TMA) row alignment because row `1` started at byte `132` (not divisible by 16).

`Swizzle<B, M, S>` solves both problems with zero extra bytes by XORing row bits into column-bank bits above the $M$-bit alignment boundary:

| layout | tile shape | padding words | 16-byte atom alignment | `(row_ways, col_ways)` |
|---|---|---:|---|---|
| naive `tile[32][32]` (`Swizzle<0, 0, 0>`) | 32x32 words | 0 | preserved | `(1, 32)` |
| `+1` padded `tile[32][33]` | 32x32 words | 32 | broken on odd rows | `(1, 1)` |
| `Swizzle<5, 0, 5>` (word index) | 32x32 words | 0 | scalar word | `(1, 1)` |
| `Swizzle<3, 2, 3>` (word) / `Swizzle<3, 4, 3>` (byte, SW128) | 8x32 words (8x128 B) | 0 | 16-byte `vec4` preserved | `(1, 1)` |

![Shared-memory bank assignments across a 32x32 float32 tile and 32 warp lanes. Switch from Naive (stride 32) to +1 Padded and XOR Swizzle<5,0,5> under Column read, then check row 1's byte offset to see why XOR swizzling reaches 1-way access without breaking 16-byte row alignment.](interactive:bank-conflicts)

> [!CHECK Why does `Swizzle<3, 4, 3>` on byte offsets equal `4 * Swizzle<3, 2, 3>` on 4-byte word indices?]
> Multiplying a 4-byte word index by 4 shifts all bits left by 2. Increasing `m_base` from `2` to `4` leaves the same low 2 word bits plus the 2 byte-within-word bits untouched, while keeping `b_bits = 3` and `s_shift = 3` aligned to the exact same row bits `[9:7]` and `vec4` column bits `[6:4]`.

## Toolkit

- `BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)` from `learnai.kit.gpumodel` exposes `analyze_word_indices(word_indices)` returning a `BankReport` with `.ways` (1 means conflict-free).

## Example

```python
# Swizzle<5, 0, 5> on a 32x32 float32 tile: row 1, col 0 -> linear 32 -> 32 ^ 1 = 33
swizzle(32, 5, 0, 5)                 # 33

# Row 3, col 5 -> linear 3 * 32 + 5 = 101 -> row 3, col (5 ^ 3 = 6) -> 102
swizzle_2d_word(3, 5, 32, 5, 0, 5)   # 102
unswizzle(102, 5, 0, 5)              # 101

# CUTLASS SW128 byte swizzle: row 1, byte 0 (offset 128) -> 128 ^ 16 = 144 (16-byte aligned)
swizzle(128, 3, 4, 3)                # 144

verify_tile_swizzle(32, 32, 0, 0, 0) # (1, 32)
verify_tile_swizzle(32, 32, 5, 0, 5) # (1, 1)
verify_tile_swizzle(8, 32, 3, 2, 3)  # (1, 1)
```

## Constraints

- All four functions run purely on CPU (`requires = "cpu"`) with exact integer equality.
- Randomized property tests check involution (`swizzle(swizzle(x)) == x`, `unswizzle(swizzle(x)) == x`), exact bijectivity onto `[0, 2^(M+S+B))`, and preservation of the low `M` alignment bits.
- Cost checks enforce `padding_words <= 0`, `row_bank_ways <= 1`, and `col_bank_ways <= 1` on `32x32` (`Swizzle<5, 0, 5>`) and `8x32` (`Swizzle<3, 2, 3>` / byte `Swizzle<3, 4, 3>`) tiles.

## Why this matters

Every high-performance Tensor Core GEMM and FlashAttention kernel in CUTLASS, CuTe, and cuBLAS moves 128-byte rows between HBM and shared memory using 16-byte asynchronous copies (`cp.async` / Hopper TMA) and reads transposed fragments with `ldmatrix`. `+1` padding breaks 16-byte alignment and cannot be used with TMA or `cp.async`. CUTLASS SW128 (`Swizzle<3, 4, 3>`) gives conflict-free shared-memory access for both row-major stores and transposed matrix loads with zero wasted shared memory.
