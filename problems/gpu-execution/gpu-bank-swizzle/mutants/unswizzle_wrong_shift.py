# BUG: unswizzle shifts the masked low bits left instead of applying the self-inverse XOR mask, breaking unswizzle(swizzle(x)) == x.
from __future__ import annotations

from learnai.kit.gpumodel import BankConflictAnalyzer


def _validate_swizzle_params(b_bits: int, m_base: int, s_shift: int) -> None:
    if b_bits < 0 or m_base < 0 or s_shift < b_bits:
        raise ValueError("invalid swizzle parameters")


def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    if offset < 0:
        raise ValueError("offset must be non-negative")
    _validate_swizzle_params(b_bits, m_base, s_shift)
    mask = ((1 << b_bits) - 1) << (m_base + s_shift)
    return offset ^ ((offset & mask) >> s_shift)


def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    if phys_offset < 0:
        raise ValueError("phys_offset must be non-negative")
    _validate_swizzle_params(b_bits, m_base, s_shift)
    low_mask = ((1 << b_bits) - 1) << m_base
    return phys_offset ^ ((phys_offset & low_mask) << s_shift)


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
