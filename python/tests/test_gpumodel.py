"""Tests for ``learnai.kit.gpumodel`` deterministic GPU hardware-model analyzers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from learnai.kit import (
    BankConflictAnalyzer,
    CacheLineAnalyzer,
    GPUSpec,
    OccupancyModel,
    RooflineModel,
)


def test_cache_line_analyzer_canonical_warp_patterns():
    analyzer = CacheLineAnalyzer(line_bytes=128, sector_bytes=32, warp_size=32)

    # Unit stride, aligned: 4 * t -> 1 line, 4 sectors, 100% efficiency
    unit = analyzer.analyze_warp([4 * t for t in range(32)], elem_bytes=4)
    assert unit.active_threads == 32
    assert unit.useful_bytes == 128
    assert unit.cache_lines == 1
    assert unit.sectors == 4
    assert math.isclose(unit.line_efficiency, 1.0)
    assert math.isclose(unit.sector_efficiency, 1.0)

    # Unit stride, misaligned +4 B: 4 * t + 4 -> 2 lines, 5 sectors, 80% sector eff
    misaligned = analyzer.analyze_warp([4 * t + 4 for t in range(32)], elem_bytes=4)
    assert misaligned.cache_lines == 2
    assert misaligned.sectors == 5
    assert math.isclose(misaligned.sector_efficiency, 0.80)
    assert math.isclose(misaligned.line_efficiency, 0.50)

    # Stride-2: 8 * t -> 2 lines, 8 sectors, 50% sector eff
    stride2 = analyzer.analyze_warp([8 * t for t in range(32)], elem_bytes=4)
    assert stride2.cache_lines == 2
    assert stride2.sectors == 8
    assert math.isclose(stride2.sector_efficiency, 0.50)

    # Stride-4: 16 * t -> 4 lines, 16 sectors, 25% sector eff
    stride4 = analyzer.analyze_warp([16 * t for t in range(32)], elem_bytes=4)
    assert stride4.cache_lines == 4
    assert stride4.sectors == 16
    assert math.isclose(stride4.sector_efficiency, 0.25)

    # Stride-32 (column of 32-col row-major f32 matrix): 128 * t -> 32 lines, 32 sectors
    stride32 = analyzer.analyze_warp([128 * t for t in range(32)], elem_bytes=4)
    assert stride32.cache_lines == 32
    assert stride32.sectors == 32
    assert math.isclose(stride32.sector_efficiency, 0.125)
    assert math.isclose(stride32.line_efficiency, 0.03125)


def test_cache_line_analyzer_masks_broadcast_and_multiwarp():
    analyzer = CacheLineAnalyzer()

    # Empty / all-masked warp
    empty = analyzer.analyze_warp([4 * t for t in range(32)], active_mask=[False] * 32)
    assert empty.active_threads == 0
    assert empty.cache_lines == 0
    assert empty.sectors == 0
    assert empty.sector_efficiency == 0.0

    # Half-active aligned warp (threads 0..15): 64 useful bytes, 2 sectors -> 100% sector eff
    half = analyzer.analyze_warp(
        np.arange(32) * 4,
        elem_bytes=4,
        active_mask=[t < 16 for t in range(32)],
    )
    assert half.active_threads == 16
    assert half.useful_bytes == 64
    assert half.cache_lines == 1
    assert half.sectors == 2
    assert math.isclose(half.sector_efficiency, 1.0)
    assert math.isclose(half.line_efficiency, 0.5)

    # Multi-warp aggregate (96 threads = 3 warps, contiguous f32)
    summary = analyzer.analyze_accesses(np.arange(96) * 4, elem_bytes=4)
    assert summary.warps == 3
    assert summary.total_lines == 3
    assert summary.total_sectors == 12
    assert summary.total_useful_bytes == 384
    assert math.isclose(summary.mean_sector_efficiency, 1.0)
    assert math.isclose(summary.mean_line_efficiency, 1.0)

    # Empty array aggregate
    none_summary = analyzer.analyze_accesses([])
    assert none_summary.warps == 0
    assert none_summary.total_sectors == 0


def test_cache_line_analyzer_validation():
    analyzer = CacheLineAnalyzer()
    with pytest.raises(ValueError, match="at most 32"):
        analyzer.analyze_warp([4 * t for t in range(33)])
    with pytest.raises(ValueError, match="non-negative"):
        analyzer.analyze_warp([-4, 0, 4])
    with pytest.raises(ValueError, match="active_mask length"):
        analyzer.analyze_warp([0, 4, 8], active_mask=[True, False])
    with pytest.raises(ValueError, match="elem_bytes"):
        analyzer.analyze_warp([0, 4], elem_bytes=0)


def test_bank_conflict_analyzer_transpose_padding_and_swizzle():
    analyzer = BankConflictAnalyzer(num_banks=32, bank_width_bytes=4, warp_size=32)

    # Naive 32x32 f32 tile column access (stride 32 words): 32-way conflict!
    col_naive = analyzer.analyze_word_indices([32 * t + 3 for t in range(32)])
    assert col_naive.ways == 32
    assert col_naive.broadcasts == 0
    assert not col_naive.conflict_free
    assert col_naive.bank_counts[3] == 32
    assert sum(col_naive.bank_counts) == 32

    # +1 padded 32x33 f32 tile column access: conflict-free (1-way)
    col_padded = analyzer.analyze_word_indices([33 * t + 3 for t in range(32)])
    assert col_padded.ways == 1
    assert col_padded.broadcasts == 0
    assert col_padded.conflict_free
    assert all(c == 1 for c in col_padded.bank_counts)

    # CUTLASS Swizzle<5, 0, 5> on 32x32 word tile: col_phys = col ^ row -> 1-way on both!
    for row in (0, 7, 19, 31):
        row_rep = analyzer.analyze_word_indices([32 * row + (c ^ row) for c in range(32)])
        assert row_rep.ways == 1 and row_rep.conflict_free
    for col in (0, 5, 17, 31):
        col_rep = analyzer.analyze_word_indices([32 * r + (col ^ r) for r in range(32)])
        assert col_rep.ways == 1 and col_rep.conflict_free

    # Broadcast: all 32 threads read the exact same word -> 1-way, 31 broadcasts, conflict-free
    bcast = analyzer.analyze_warp([12] * 32)
    assert bcast.ways == 1
    assert bcast.broadcasts == 31
    assert bcast.conflict_free
    assert bcast.bank_counts[3] == 1

    # Stride-2 words: 2-way conflict (16 distinct banks hit twice each)
    stride2 = analyzer.analyze_warp([8 * t for t in range(32)])
    assert stride2.ways == 2
    assert stride2.broadcasts == 0
    assert not stride2.conflict_free

    # Empty mask -> 0 ways, conflict-free
    masked = analyzer.analyze_warp([0] * 32, active_mask=[False] * 32)
    assert masked.ways == 0
    assert masked.conflict_free


def test_occupancy_model_a100_and_h100_limiters():
    assert GPUSpec.A100.smem_per_sm_bytes == 164 * 1024
    assert GPUSpec.H100.smem_per_sm_bytes == 228 * 1024
    assert GPUSpec.A100.max_threads_per_sm == 2048

    # 100% occupancy (warp-saturated): 256 threads (8 warps), 32 regs/thread, 0 smem
    full = OccupancyModel.compute(GPUSpec.A100, threads_per_block=256, regs_per_thread=32, smem_bytes=0)
    assert full.warps_per_block == 8
    assert full.blocks_by_warps == 8
    assert full.blocks_by_regs == 8
    assert full.active_blocks == 8
    assert full.active_warps == 64
    assert math.isclose(full.occupancy, 1.0)
    assert full.limiter == "warps"

    # Register-limited: 256 threads, 64 regs/thread -> 4 blocks, 50% occupancy
    reg_lim = OccupancyModel.compute(GPUSpec.A100, threads_per_block=256, regs_per_thread=64, smem_bytes=0)
    assert reg_lim.blocks_by_regs == 4
    assert reg_lim.active_blocks == 4
    assert math.isclose(reg_lim.occupancy, 0.5)
    assert reg_lim.limiter == "registers"

    # Shared-memory-limited: 64 KB/block on A100 (164 KB -> 2 blocks) vs H100 (228 KB -> 3 blocks)
    smem_a100 = OccupancyModel.compute(
        GPUSpec.A100, threads_per_block=256, regs_per_thread=32, smem_bytes=64 * 1024
    )
    smem_h100 = OccupancyModel.compute(
        GPUSpec.H100, threads_per_block=256, regs_per_thread=32, smem_bytes=64 * 1024
    )
    assert smem_a100.active_blocks == 2 and smem_a100.limiter == "shared_memory"
    assert smem_h100.active_blocks == 3 and smem_h100.limiter == "shared_memory"
    assert math.isclose(smem_h100.occupancy, 24 / 64)

    # Block-count-limited: 32 threads (1 warp) -> 32 max blocks/SM -> 50% occupancy
    blk_lim = OccupancyModel.compute(GPUSpec.A100, threads_per_block=32, regs_per_thread=16, smem_bytes=0)
    assert blk_lim.blocks_by_warps == 64
    assert blk_lim.active_blocks == 32
    assert math.isclose(blk_lim.occupancy, 0.5)
    assert blk_lim.limiter == "blocks"

    # Invalid inputs raise
    with pytest.raises(ValueError, match="threads_per_block"):
        OccupancyModel.compute(GPUSpec.A100, threads_per_block=2048, regs_per_thread=32)
    with pytest.raises(ValueError, match="regs_per_thread"):
        OccupancyModel.compute(GPUSpec.A100, threads_per_block=256, regs_per_thread=300)


def test_roofline_model_memory_and_compute_bound():
    peak_flops = 495e12  # H100 TF32 dense
    peak_bw = 3.35e12  # H100 HBM3

    # Elementwise op (AI = 0.25 FLOP/B): deeply memory-bound
    ew = RooflineModel.evaluate(
        flops=1e9,
        bytes_moved=4e9,
        peak_flops_per_s=peak_flops,
        peak_bw_bytes_per_s=peak_bw,
    )
    assert math.isclose(ew.arithmetic_intensity, 0.25)
    assert math.isclose(ew.ridge_point, peak_flops / peak_bw)
    assert math.isclose(ew.attainable_flops_per_s, 0.25 * peak_bw)
    assert ew.bound == "memory"

    # Large GEMM (AI = 300 FLOP/B > ridge ~147.8): compute-bound
    gemm = RooflineModel.evaluate(
        flops=300e9,
        bytes_moved=1e9,
        peak_flops_per_s=peak_flops,
        peak_bw_bytes_per_s=peak_bw,
    )
    assert math.isclose(gemm.arithmetic_intensity, 300.0)
    assert math.isclose(gemm.attainable_flops_per_s, peak_flops)
    assert gemm.bound == "compute"

    with pytest.raises(ValueError, match="bytes_moved"):
        RooflineModel.evaluate(100.0, 0.0, peak_flops, peak_bw)
