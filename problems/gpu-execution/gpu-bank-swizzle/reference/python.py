from __future__ import annotations

from learnai.kit.gpumodel import BankConflictAnalyzer


def _validate_swizzle_params(b_bits: int, m_base: int, s_shift: int) -> None:
    if b_bits < 0:
        raise ValueError(f"b_bits must be non-negative, got {b_bits}")
    if m_base < 0:
        raise ValueError(f"m_base must be non-negative, got {m_base}")
    if s_shift < b_bits:
        raise ValueError(f"s_shift ({s_shift}) must be >= b_bits ({b_bits}) for disjoint XOR fields")


def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    """Apply the CUTLASS/CuTe XOR swizzle Swizzle<B, M, S> to a non-negative offset."""
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    _validate_swizzle_params(b_bits, m_base, s_shift)
    mask = ((1 << b_bits) - 1) << (m_base + s_shift)
    return offset ^ ((offset & mask) >> s_shift)


def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    """Invert Swizzle<B, M, S>. Because s_shift >= b_bits, swizzle is its own inverse."""
    return swizzle(phys_offset, b_bits, m_base, s_shift)


def swizzle_2d_word(
    row: int,
    col: int,
    row_stride: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> int:
    """Map logical 2-D tile coordinate (row, col) to its swizzled 1-D word index."""
    if row < 0:
        raise ValueError(f"row must be non-negative, got {row}")
    if row_stride < 1:
        raise ValueError(f"row_stride must be >= 1, got {row_stride}")
    if col < 0 or col >= row_stride:
        raise ValueError(f"col must be in [0, {row_stride}), got {col}")
    linear = row * row_stride + col
    return swizzle(linear, b_bits, m_base, s_shift)


def verify_tile_swizzle(
    rows: int,
    cols: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> tuple[int, int]:
    """Return (max_row_ways, max_col_ways) across all rows and columns of a swizzled tile."""
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")
    if cols < 1:
        raise ValueError(f"cols must be >= 1, got {cols}")
    _validate_swizzle_params(b_bits, m_base, s_shift)

    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)

    max_row_ways = 0
    for r in range(rows):
        row_words = [swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for c in range(cols)]
        for start in range(0, cols, 32):
            rep = analyzer.analyze_word_indices(row_words[start : start + 32])
            max_row_ways = max(max_row_ways, rep.ways)

    max_col_ways = 0
    for c in range(cols):
        col_words = [swizzle_2d_word(r, c, cols, b_bits, m_base, s_shift) for r in range(rows)]
        for start in range(0, rows, 32):
            rep = analyzer.analyze_word_indices(col_words[start : start + 32])
            max_col_ways = max(max_col_ways, rep.ways)

    return (max_row_ways, max_col_ways)
