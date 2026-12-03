from __future__ import annotations

from learnai.kit.gpumodel import BankConflictAnalyzer


def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    """Apply the CUTLASS/CuTe XOR swizzle ``Swizzle<B, M, S>`` to a non-negative offset.

    Args:
        offset: Non-negative logical linear offset (in words or bytes).
        b_bits: Width ``B`` (>= 0) of the XOR bitfield.
        m_base: Number ``M`` (>= 0) of low-order bits kept unchanged (atom alignment).
        s_shift: Right-shift distance ``S`` (>= ``b_bits``) between source and target bitfields.

    Returns:
        Swizzled physical offset ``offset ^ ((offset & (((1 << B) - 1) << (M + S))) >> S)``.
    """
    raise NotImplementedError


def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    """Invert ``Swizzle<B, M, S>`` from a physical offset back to its logical offset.

    Args:
        phys_offset: Non-negative swizzled physical offset.
        b_bits: Width ``B`` (>= 0) of the XOR bitfield.
        m_base: Number ``M`` (>= 0) of preserved low-order bits.
        s_shift: Shift distance ``S`` (>= ``b_bits``).

    Returns:
        Original logical offset satisfying ``unswizzle(swizzle(x, B, M, S), B, M, S) == x``.
    """
    raise NotImplementedError


def swizzle_2d_word(
    row: int,
    col: int,
    row_stride: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> int:
    """Map a 2-D tile word coordinate ``(row, col)`` to its swizzled 1-D physical word index.

    Args:
        row: Non-negative row index.
        col: Column index in ``[0, row_stride)``.
        row_stride: Positive number of 4-byte words per row.
        b_bits: Swizzle parameter ``B`` (>= 0).
        m_base: Swizzle parameter ``M`` (>= 0).
        s_shift: Swizzle parameter ``S`` (>= ``b_bits``).

    Returns:
        Swizzled 4-byte word index for ``row * row_stride + col``.
    """
    raise NotImplementedError


def verify_tile_swizzle(
    rows: int,
    cols: int,
    b_bits: int,
    m_base: int,
    s_shift: int,
) -> tuple[int, int]:
    """Measure worst-case row and column shared-memory bank conflicts for a swizzled tile.

    Args:
        rows: Number of rows in the tile (>= 1).
        cols: Number of 4-byte words per row (>= 1).
        b_bits: Swizzle parameter ``B`` (>= 0).
        m_base: Swizzle parameter ``M`` (>= 0).
        s_shift: Swizzle parameter ``S`` (>= ``b_bits``).

    Returns:
        ``(max_row_ways, max_col_ways)`` computed via ``BankConflictAnalyzer`` (32 banks,
        4-byte words, 32-thread warps) across all rows and all columns.
    """
    raise NotImplementedError
