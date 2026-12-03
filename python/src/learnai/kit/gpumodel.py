"""Deterministic GPU hardware-model analyzers for compiler and kernel exercises.

    from learnai.kit.gpumodel import (
        BankConflictAnalyzer,
        CacheLineAnalyzer,
        GPUSpec,
        OccupancyModel,
        RooflineModel,
    )

These models implement the architectural rules of modern NVIDIA GPUs (Ampere A100 /
Hopper H100) without needing a physical GPU:

- ``CacheLineAnalyzer``: 128-byte L1 cache-line and 32-byte L2 sector global-memory
  coalescing counts and efficiency per 32-thread warp or across a 1-D thread array.
- ``BankConflictAnalyzer``: 32-bank, 4-byte-word shared-memory bank conflict degree
  (N-way serialization) with the broadcast exception for threads reading the exact
  same word.
- ``GPUSpec`` and ``OccupancyModel``: SM active-block and active-warp occupancy bounds
  from threads per block, registers per thread, and shared memory per block.
- ``RooflineModel``: arithmetic intensity, ridge point, attainable FLOP/s, and
  memory- vs compute-bound classification.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True)
class CoalescingReport:
    """Global-memory coalescing metrics for a single warp access."""

    active_threads: int
    useful_bytes: int
    cache_lines: int
    sectors: int
    line_efficiency: float
    sector_efficiency: float


@dataclass(frozen=True)
class CoalescingSummary:
    """Aggregate global-memory coalescing metrics across one or more warps."""

    warps: int
    total_lines: int
    total_sectors: int
    total_useful_bytes: int
    mean_sector_efficiency: float
    mean_line_efficiency: float


class CacheLineAnalyzer:
    """Counts 128 B L1 cache-line and 32 B L2 sector transactions per warp."""

    def __init__(
        self,
        line_bytes: int = 128,
        sector_bytes: int = 32,
        warp_size: int = 32,
    ) -> None:
        if line_bytes <= 0 or sector_bytes <= 0 or warp_size <= 0:
            raise ValueError("line_bytes, sector_bytes, and warp_size must be positive")
        self.line_bytes = int(line_bytes)
        self.sector_bytes = int(sector_bytes)
        self.warp_size = int(warp_size)

    def analyze_warp(
        self,
        byte_addrs: Sequence[int] | Any,
        elem_bytes: int = 4,
        active_mask: Sequence[bool] | Any | None = None,
    ) -> CoalescingReport:
        """Analyze one warp's global-memory load or store at ``byte_addrs``.

        Each active thread accesses ``[addr, addr + elem_bytes)``. Returns the number of
        distinct cache lines and sectors touched, plus efficiency ratios in ``[0, 1]``.
        """
        if elem_bytes <= 0:
            raise ValueError(f"elem_bytes must be positive, got {elem_bytes}")
        addrs_list = list(byte_addrs)
        if len(addrs_list) > self.warp_size:
            raise ValueError(
                f"a single warp has at most {self.warp_size} threads, got {len(addrs_list)}"
            )
        if active_mask is not None:
            mask_list = list(active_mask)
            if len(mask_list) != len(addrs_list):
                raise ValueError(
                    f"active_mask length ({len(mask_list)}) must match byte_addrs "
                    f"length ({len(addrs_list)})"
                )
            active_addrs = [int(a) for a, m in zip(addrs_list, mask_list) if bool(m)]
        else:
            active_addrs = [int(a) for a in addrs_list]

        for addr in active_addrs:
            if addr < 0:
                raise ValueError(f"byte addresses must be non-negative, got {addr}")

        active_threads = len(active_addrs)
        if active_threads == 0:
            return CoalescingReport(
                active_threads=0,
                useful_bytes=0,
                cache_lines=0,
                sectors=0,
                line_efficiency=0.0,
                sector_efficiency=0.0,
            )

        lines: set[int] = set()
        sectors: set[int] = set()
        last_offset = elem_bytes - 1
        line_b = self.line_bytes
        sector_b = self.sector_bytes
        for addr in active_addrs:
            end = addr + last_offset
            lines.update(range(addr // line_b, end // line_b + 1))
            sectors.update(range(addr // sector_b, end // sector_b + 1))

        useful_bytes = active_threads * elem_bytes
        n_lines = len(lines)
        n_sectors = len(sectors)
        line_eff = min(1.0, useful_bytes / (n_lines * line_b))
        sector_eff = min(1.0, useful_bytes / (n_sectors * sector_b))
        return CoalescingReport(
            active_threads=active_threads,
            useful_bytes=useful_bytes,
            cache_lines=n_lines,
            sectors=n_sectors,
            line_efficiency=line_eff,
            sector_efficiency=sector_eff,
        )

    def analyze_accesses(
        self,
        byte_addrs: Sequence[int] | Any,
        elem_bytes: int = 4,
        active_mask: Sequence[bool] | Any | None = None,
    ) -> CoalescingSummary:
        """Split a 1-D per-thread address array into warps and aggregate coalescing stats."""
        addrs_list = list(byte_addrs)
        mask_list = list(active_mask) if active_mask is not None else None
        if mask_list is not None and len(mask_list) != len(addrs_list):
            raise ValueError(
                f"active_mask length ({len(mask_list)}) must match byte_addrs "
                f"length ({len(addrs_list)})"
            )
        if not addrs_list:
            return CoalescingSummary(
                warps=0,
                total_lines=0,
                total_sectors=0,
                total_useful_bytes=0,
                mean_sector_efficiency=0.0,
                mean_line_efficiency=0.0,
            )

        reports: list[CoalescingReport] = []
        step = self.warp_size
        for start in range(0, len(addrs_list), step):
            chunk = addrs_list[start : start + step]
            mchunk = mask_list[start : start + step] if mask_list is not None else None
            reports.append(self.analyze_warp(chunk, elem_bytes=elem_bytes, active_mask=mchunk))

        warps = len(reports)
        return CoalescingSummary(
            warps=warps,
            total_lines=sum(r.cache_lines for r in reports),
            total_sectors=sum(r.sectors for r in reports),
            total_useful_bytes=sum(r.useful_bytes for r in reports),
            mean_sector_efficiency=sum(r.sector_efficiency for r in reports) / warps,
            mean_line_efficiency=sum(r.line_efficiency for r in reports) / warps,
        )


@dataclass(frozen=True)
class BankReport:
    """Shared-memory bank-conflict analysis for a single warp."""

    ways: int
    bank_counts: tuple[int, ...]
    broadcasts: int
    conflict_free: bool


class BankConflictAnalyzer:
    """Models shared-memory bank conflicts with the same-word broadcast exception.

    Word index is ``byte_addr // bank_width_bytes`` and bank index is
    ``word % num_banks``. Multiple threads accessing the exact same word are served in
    one cycle via broadcast (counted once in that bank, zero conflict).
    """

    def __init__(
        self,
        num_banks: int = 32,
        bank_width_bytes: int = 4,
        warp_size: int = 32,
    ) -> None:
        if num_banks <= 0 or bank_width_bytes <= 0 or warp_size <= 0:
            raise ValueError("num_banks, bank_width_bytes, and warp_size must be positive")
        self.num_banks = int(num_banks)
        self.bank_width_bytes = int(bank_width_bytes)
        self.warp_size = int(warp_size)

    def _analyze_words(self, words: list[int]) -> BankReport:
        if not words:
            return BankReport(
                ways=0,
                bank_counts=(0,) * self.num_banks,
                broadcasts=0,
                conflict_free=True,
            )
        bank_words: list[set[int]] = [set() for _ in range(self.num_banks)]
        for word in words:
            bank_words[word % self.num_banks].add(word)
        counts = tuple(len(s) for s in bank_words)
        ways = max(counts)
        broadcasts = len(words) - sum(counts)
        return BankReport(
            ways=ways,
            bank_counts=counts,
            broadcasts=broadcasts,
            conflict_free=ways <= 1,
        )

    def analyze_warp(
        self,
        byte_addrs: Sequence[int] | Any,
        active_mask: Sequence[bool] | Any | None = None,
    ) -> BankReport:
        """Analyze one warp's shared-memory accesses given byte addresses."""
        addrs_list = list(byte_addrs)
        if len(addrs_list) > self.warp_size:
            raise ValueError(
                f"a single warp has at most {self.warp_size} threads, got {len(addrs_list)}"
            )
        if active_mask is not None:
            mask_list = list(active_mask)
            if len(mask_list) != len(addrs_list):
                raise ValueError(
                    f"active_mask length ({len(mask_list)}) must match byte_addrs "
                    f"length ({len(addrs_list)})"
                )
            active_addrs = [int(a) for a, m in zip(addrs_list, mask_list) if bool(m)]
        else:
            active_addrs = [int(a) for a in addrs_list]

        for addr in active_addrs:
            if addr < 0:
                raise ValueError(f"byte addresses must be non-negative, got {addr}")
        words = [addr // self.bank_width_bytes for addr in active_addrs]
        return self._analyze_words(words)

    def analyze_word_indices(
        self,
        word_indices: Sequence[int] | Any,
        active_mask: Sequence[bool] | Any | None = None,
    ) -> BankReport:
        """Analyze one warp's shared-memory accesses given 4-byte word indices."""
        words_list = list(word_indices)
        if len(words_list) > self.warp_size:
            raise ValueError(
                f"a single warp has at most {self.warp_size} threads, got {len(words_list)}"
            )
        if active_mask is not None:
            mask_list = list(active_mask)
            if len(mask_list) != len(words_list):
                raise ValueError(
                    f"active_mask length ({len(mask_list)}) must match word_indices "
                    f"length ({len(words_list)})"
                )
            active_words = [int(w) for w, m in zip(words_list, mask_list) if bool(m)]
        else:
            active_words = [int(w) for w in words_list]

        for word in active_words:
            if word < 0:
                raise ValueError(f"word indices must be non-negative, got {word}")
        return self._analyze_words(active_words)


@dataclass(frozen=True)
class GPUSpec:
    """SM and device hardware parameters for occupancy and roofline models."""

    name: str
    warp_size: int = 32
    max_warps_per_sm: int = 64
    max_threads_per_block: int = 1024
    max_blocks_per_sm: int = 32
    regs_per_sm: int = 65536
    max_regs_per_thread: int = 255
    smem_per_sm_bytes: int = 164 * 1024
    peak_fp32_tflops: float = 19.5
    peak_bw_tb_s: float = 2.0

    A100: ClassVar[GPUSpec]
    H100: ClassVar[GPUSpec]

    @property
    def max_threads_per_sm(self) -> int:
        return self.max_warps_per_sm * self.warp_size

    @property
    def peak_fp32_flops_per_s(self) -> float:
        return self.peak_fp32_tflops * 1e12

    @property
    def peak_bw_bytes_per_s(self) -> float:
        return self.peak_bw_tb_s * 1e12


GPUSpec.A100 = GPUSpec(
    name="A100",
    warp_size=32,
    max_warps_per_sm=64,
    max_threads_per_block=1024,
    max_blocks_per_sm=32,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    smem_per_sm_bytes=164 * 1024,
    peak_fp32_tflops=19.5,
    peak_bw_tb_s=2.0,
)

GPUSpec.H100 = GPUSpec(
    name="H100",
    warp_size=32,
    max_warps_per_sm=64,
    max_threads_per_block=1024,
    max_blocks_per_sm=32,
    regs_per_sm=65536,
    max_regs_per_thread=255,
    smem_per_sm_bytes=228 * 1024,
    peak_fp32_tflops=67.0,
    peak_bw_tb_s=3.35,
)


@dataclass(frozen=True)
class OccupancyReport:
    """SM occupancy calculation breakdown and limiting resource."""

    warps_per_block: int
    blocks_by_warps: int
    blocks_by_regs: int
    blocks_by_smem: int
    active_blocks: int
    active_warps: int
    occupancy: float
    limiter: str


class OccupancyModel:
    """Computes SM warp occupancy from block size, register count, and shared memory."""

    @staticmethod
    def compute(
        spec: GPUSpec,
        threads_per_block: int,
        regs_per_thread: int,
        smem_bytes: int = 0,
    ) -> OccupancyReport:
        """Compute active blocks, active warps, occupancy fraction, and limiting resource."""
        if threads_per_block <= 0 or threads_per_block > spec.max_threads_per_block:
            raise ValueError(
                f"threads_per_block must be in [1, {spec.max_threads_per_block}], "
                f"got {threads_per_block}"
            )
        if regs_per_thread < 0 or regs_per_thread > spec.max_regs_per_thread:
            raise ValueError(
                f"regs_per_thread must be in [0, {spec.max_regs_per_thread}], "
                f"got {regs_per_thread}"
            )
        if smem_bytes < 0:
            raise ValueError(f"smem_bytes must be non-negative, got {smem_bytes}")

        warps_per_block = math.ceil(threads_per_block / spec.warp_size)
        blocks_by_warps = spec.max_warps_per_sm // warps_per_block

        if regs_per_thread > 0:
            regs_per_block = warps_per_block * spec.warp_size * regs_per_thread
            blocks_by_regs = spec.regs_per_sm // regs_per_block
        else:
            blocks_by_regs = spec.max_blocks_per_sm

        if smem_bytes > 0:
            blocks_by_smem = spec.smem_per_sm_bytes // smem_bytes
        else:
            blocks_by_smem = spec.max_blocks_per_sm

        active_blocks = min(
            spec.max_blocks_per_sm,
            blocks_by_warps,
            blocks_by_regs,
            blocks_by_smem,
        )
        active_warps = active_blocks * warps_per_block
        occupancy = active_warps / spec.max_warps_per_sm

        # Determine the active limiter. When registers or shared memory are unused (0),
        # they do not cap occupancy even if their sentinel equals max_blocks_per_sm.
        if active_blocks == blocks_by_warps:
            limiter = "warps"
        elif regs_per_thread > 0 and active_blocks == blocks_by_regs:
            limiter = "registers"
        elif smem_bytes > 0 and active_blocks == blocks_by_smem:
            limiter = "shared_memory"
        else:
            limiter = "blocks"

        return OccupancyReport(
            warps_per_block=warps_per_block,
            blocks_by_warps=blocks_by_warps,
            blocks_by_regs=blocks_by_regs,
            blocks_by_smem=blocks_by_smem,
            active_blocks=active_blocks,
            active_warps=active_warps,
            occupancy=occupancy,
            limiter=limiter,
        )


@dataclass(frozen=True)
class RooflineReport:
    """Roofline performance evaluation for a kernel or workload."""

    arithmetic_intensity: float
    ridge_point: float
    attainable_flops_per_s: float
    bound: str


class RooflineModel:
    """Williams-Waterman-Patterson roofline performance bound."""

    @staticmethod
    def evaluate(
        flops: float,
        bytes_moved: float,
        peak_flops_per_s: float,
        peak_bw_bytes_per_s: float,
    ) -> RooflineReport:
        """Return arithmetic intensity, ridge point, attainable FLOP/s, and bound."""
        if flops < 0:
            raise ValueError(f"flops must be non-negative, got {flops}")
        if bytes_moved <= 0:
            raise ValueError(f"bytes_moved must be positive, got {bytes_moved}")
        if peak_flops_per_s <= 0 or peak_bw_bytes_per_s <= 0:
            raise ValueError("peak_flops_per_s and peak_bw_bytes_per_s must be positive")

        ai = float(flops) / float(bytes_moved)
        ridge = float(peak_flops_per_s) / float(peak_bw_bytes_per_s)
        attainable = min(float(peak_flops_per_s), ai * float(peak_bw_bytes_per_s))
        bound = "memory" if ai < ridge else "compute"
        return RooflineReport(
            arithmetic_intensity=ai,
            ridge_point=ridge,
            attainable_flops_per_s=attainable,
            bound=bound,
        )
