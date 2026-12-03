"""Tests for gpu-bank-swizzle."""

from __future__ import annotations

from learnai.judge import case, check
from learnai.kit.gpumodel import BankConflictAnalyzer


@case("worked example: Swizzle<5, 0, 5> on 32x32 FP32 and Swizzle<3, 4, 3> on 128-byte rows", public=True)
def worked_example(ctx):
    check.equal(ctx.solution.swizzle(32, 5, 0, 5), 33, label="swizzle(32, 5, 0, 5)")
    check.equal(ctx.solution.swizzle_2d_word(3, 5, 32, 5, 0, 5), 102, label="swizzle_2d_word(3, 5, 32)")
    check.equal(ctx.solution.unswizzle(102, 5, 0, 5), 101, label="unswizzle(102, 5, 0, 5)")
    check.equal(ctx.solution.swizzle(128, 3, 4, 3), 144, label="SW128 byte swizzle(128, 3, 4, 3)")
    check.equal(ctx.solution.verify_tile_swizzle(32, 32, 0, 0, 0), (1, 32), label="unswizzled 32x32")
    check.equal(ctx.solution.verify_tile_swizzle(32, 32, 5, 0, 5), (1, 1), label="Swizzle<5,0,5> 32x32")
    check.equal(ctx.solution.verify_tile_swizzle(8, 32, 3, 2, 3), (1, 1), label="Swizzle<3,2,3> 8x32")


@case("32x32 FP32 tile with Swizzle<5, 0, 5> achieves 1-way rows/cols with 0 padding words", public=True)
def fp32_tile_zero_padding_cost(ctx):
    # Catches no_swizzle_identity, plus_one_padding_not_swizzle, or_instead_of_xor, and verify_ignores_columns.
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)

    phys_grid = [
        [ctx.solution.swizzle_2d_word(r, c, 32, 5, 0, 5) for c in range(32)]
        for r in range(32)
    ]
    flat = [w for row in phys_grid for w in row]
    check.equal(len(set(flat)), 1024, label="bijection over 1024 words")
    padding_words = (max(flat) + 1) - 1024
    check.at_most("padding_words", padding_words, 0, unit="words")

    # Independently check bank ways directly from swizzle_2d_word.
    row_ways = max(analyzer.analyze_word_indices(phys_grid[r]).ways for r in range(32))
    col_ways = max(
        analyzer.analyze_word_indices([phys_grid[r][c] for r in range(32)]).ways for c in range(32)
    )
    check.at_most("row_bank_ways", row_ways, 1, unit="ways")
    check.at_most("col_bank_ways", col_ways, 1, unit="ways")

    # Verify reported tuple matches independent analyzer.
    check.equal(ctx.solution.verify_tile_swizzle(32, 32, 5, 0, 5), (1, 1), label="verify 32x32 swizzled")
    check.equal(ctx.solution.verify_tile_swizzle(32, 32, 0, 0, 0), (1, 32), label="verify 32x32 unswizzled")


@case("CUTLASS SW128 Swizzle<3, 4, 3> (bytes) and Swizzle<3, 2, 3> (words) preserve 16-byte vec4 atoms", public=True)
def sw128_vector_alignment_and_banks(ctx):
    # Catches wrong_mask_shift and no_swizzle_identity.
    # On 8 rows x 32 words (8 rows x 128 bytes), every 4-word (16-byte) vec4 atom must stay contiguous
    # and 16-byte aligned in byte offsets, with 1-way bank access across both rows and columns.
    seen_words: set[int] = set()
    for r in range(8):
        for v in range(8):  # 8 vec4 atoms per 32-word row
            base_word = r * 32 + v * 4
            sw_word_0 = ctx.solution.swizzle_2d_word(r, v * 4, 32, 3, 2, 3)
            check.equal(sw_word_0 % 4, 0, label=f"4-word alignment ({r}, {v})")
            for lane in range(4):
                w = ctx.solution.swizzle_2d_word(r, v * 4 + lane, 32, 3, 2, 3)
                check.equal(w, sw_word_0 + lane, label=f"vec4 contiguity ({r}, {v}, {lane})")
                seen_words.add(w)

                byte_off = (base_word + lane) * 4
                sw_byte = ctx.solution.swizzle(byte_off, 3, 4, 3)
                check.equal(sw_byte, w * 4, label=f"SW128 byte==4*word ({r}, {v}, {lane})")
                if lane == 0:
                    check.equal(sw_byte % 16, 0, label=f"16-byte alignment ({r}, {v})")

    check.equal(len(seen_words), 256, label="distinct words in 8x32 tile")
    check.at_most("sw128_padding_words", (max(seen_words) + 1) - 256, 0, unit="words")
    check.equal(ctx.solution.verify_tile_swizzle(8, 32, 3, 2, 3), (1, 1), label="verify 8x32 SW128")


@case("property: Swizzle<B, M, S> is an involution, bijection, and preserves low M bits")
def swizzle_involution_and_bijection_property(ctx):
    # Catches or_instead_of_xor, unswizzle_wrong_shift, and wrong_mask_shift.
    def prop(rng):
        b_bits = int(rng.integers(0, 6))
        m_base = int(rng.integers(0, 5))
        s_shift = int(rng.integers(b_bits, b_bits + 4))
        low_mask = (1 << m_base) - 1

        # Check random large offsets for involution and low-M preservation.
        for _ in range(16):
            off = int(rng.integers(0, 1 << 16))
            phys = ctx.solution.swizzle(off, b_bits, m_base, s_shift)
            check.equal(phys & low_mask, off & low_mask, label="low M bits preserved")
            check.equal(
                ctx.solution.swizzle(phys, b_bits, m_base, s_shift),
                off,
                label="swizzle(swizzle(x)) == x",
            )
            check.equal(
                ctx.solution.unswizzle(phys, b_bits, m_base, s_shift),
                off,
                label="unswizzle(swizzle(x)) == x",
            )

        # Check full bijection on one complete swizzle domain when small enough.
        domain_bits = m_base + s_shift + b_bits
        if domain_bits <= 10:
            size = 1 << domain_bits
            mapped = [ctx.solution.swizzle(i, b_bits, m_base, s_shift) for i in range(size)]
            check.equal(len(set(mapped)), size, label=f"bijection on [0, {size})")
            check.equal(min(mapped), 0, label="min mapped offset")
            check.equal(max(mapped), size - 1, label="max mapped offset")

    check.forall(prop, trials=25)


@case("verify_tile_swizzle accurately reports partial conflicts and non-32x32 tiles")
def verify_partial_conflicts_and_shapes(ctx):
    # Catches verify_ignores_columns and hardcoded (1, 1) implementations.
    # 32x32 with Swizzle<3, 2, 3> cycles over 8 rows -> 32/8 = 4-way column conflict, 1-way row.
    check.equal(ctx.solution.verify_tile_swizzle(32, 32, 3, 2, 3), (1, 4), label="32x32 Swizzle<3,2,3>")
    # 16x16 unswizzled (row_stride=16): column stride 16 hits 2 banks -> 16/2 = 8-way column conflict.
    check.equal(ctx.solution.verify_tile_swizzle(16, 16, 0, 0, 0), (1, 8), label="16x16 unswizzled")
    # 16x16 with Swizzle<4, 0, 4>: col ^ row permutes low 4 bits, while row bit 0 shifts by 16 -> 1-way!
    check.equal(ctx.solution.verify_tile_swizzle(16, 16, 4, 0, 4), (1, 1), label="16x16 Swizzle<4,0,4>")
    # 64x32 with Swizzle<5, 0, 5>: two 32-row warps per column, each 32-row warp is 1-way!
    check.equal(ctx.solution.verify_tile_swizzle(64, 32, 5, 0, 5), (1, 1), label="64x32 Swizzle<5,0,5>")
    # cols > 32: rows must also be sliced into 32-thread warps (catches missing row warp chunking).
    check.equal(ctx.solution.verify_tile_swizzle(32, 64, 5, 0, 5), (1, 2), label="32x64 Swizzle<5,0,5>")
    check.equal(ctx.solution.verify_tile_swizzle(32, 64, 5, 0, 6), (1, 1), label="32x64 Swizzle<5,0,6>")
    check.equal(ctx.solution.verify_tile_swizzle(8, 64, 3, 2, 3), (1, 2), label="8x64 Swizzle<3,2,3>")


@case("parameter validation for swizzle, unswizzle, swizzle_2d_word, and verify_tile_swizzle")
def parameter_validation(ctx):
    check.raises(ValueError, ctx.solution.swizzle, -1, 3, 0, 3, label="negative offset")
    check.raises(ValueError, ctx.solution.swizzle, 0, -1, 0, 0, label="negative b_bits")
    check.raises(ValueError, ctx.solution.swizzle, 0, 3, -1, 3, label="negative m_base")
    check.raises(ValueError, ctx.solution.swizzle, 0, 4, 0, 3, label="s_shift < b_bits")
    check.raises(ValueError, ctx.solution.unswizzle, -1, 3, 0, 3, label="negative phys_offset")
    check.raises(ValueError, ctx.solution.swizzle_2d_word, -1, 0, 32, 5, 0, 5, label="row < 0")
    check.raises(ValueError, ctx.solution.swizzle_2d_word, 0, 32, 32, 5, 0, 5, label="col >= row_stride")
    check.raises(ValueError, ctx.solution.swizzle_2d_word, 0, 0, 0, 5, 0, 5, label="row_stride == 0")
    check.raises(ValueError, ctx.solution.verify_tile_swizzle, 0, 32, 5, 0, 5, label="rows == 0")
    check.raises(ValueError, ctx.solution.verify_tile_swizzle, 32, 0, 5, 0, 5, label="cols == 0")
