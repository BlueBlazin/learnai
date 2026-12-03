"""Tests for gpu-memory-coalescing."""

from __future__ import annotations

import numpy as np

from learnai.judge import case, check
from learnai.kit import CacheLineAnalyzer, Guarded, check_guard, guard
from learnai.kit.wgpukit import WGPUContext


class GuardedWGPU(Guarded, WGPUContext):
    label = "ctx"
    refused = Guarded.refused | {"reset_counters", "fresh_counters"}


@case("worked example (CPU): AoS-to-SoA layout and warp coalescing efficiency", public=True)
def worked_example_cpu(ctx):
    x_aos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    got_soa = ctx.solution.aos_to_soa(x_aos.copy())
    expected_soa = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=np.float32)
    check.that(
        isinstance(got_soa, np.ndarray),
        f"aos_to_soa: expected np.ndarray, got {type(got_soa).__name__}",
    )
    check.that(got_soa.flags["C_CONTIGUOUS"], "aos_to_soa: output must be C-contiguous")
    check.allclose(got_soa, expected_soa, label="aos_to_soa")

    analyzer = CacheLineAnalyzer(line_bytes=128, sector_bytes=32, warp_size=32)

    soa_addrs, soa_mask = ctx.solution.warp_channel_byte_addrs(64, 4, 1, 0, layout="soa")
    check.equal(soa_addrs, [256 + 4 * lane for lane in range(32)], label="SoA byte addresses")
    check.equal(soa_mask, [True] * 32, label="SoA active mask")
    soa_rep = analyzer.analyze_warp(soa_addrs, elem_bytes=4, active_mask=soa_mask)
    check.equal(soa_rep.cache_lines, 1, label="SoA cache lines")
    check.equal(soa_rep.sectors, 4, label="SoA sectors")
    check.allclose(soa_rep.sector_efficiency, 1.0, label="SoA sector efficiency")
    ctx.metric("soa_sector_efficiency", soa_rep.sector_efficiency, "", limit=1.0, higher_is_better=True)

    aos_addrs, aos_mask = ctx.solution.warp_channel_byte_addrs(64, 4, 1, 0, layout="aos")
    check.equal(aos_addrs, [(lane * 4 + 1) * 4 for lane in range(32)], label="AoS byte addresses")
    check.equal(aos_mask, [True] * 32, label="AoS active mask")
    aos_rep = analyzer.analyze_warp(aos_addrs, elem_bytes=4, active_mask=aos_mask)
    check.equal(aos_rep.sectors, 16, label="AoS sectors")
    check.allclose(aos_rep.sector_efficiency, 0.25, label="AoS sector efficiency")


@case("coalescing across warps, partial trailing warp, and unaligned channel stride", public=True)
def coalescing_patterns(ctx):
    analyzer = CacheLineAnalyzer(line_bytes=128, sector_bytes=32, warp_size=32)

    # 128 items, 8 channels: every SoA warp is 100% efficient; AoS is 12.5% (32 sectors).
    for ch in (0, 3, 7):
        for wid in range(4):
            addrs, mask = ctx.solution.warp_channel_byte_addrs(128, 8, ch, wid, layout="soa")
            rep = analyzer.analyze_warp(addrs, elem_bytes=4, active_mask=mask)
            check.equal(rep.sectors, 4, label=f"SoA sectors ch={ch} warp={wid}")
            check.allclose(rep.sector_efficiency, 1.0, label=f"SoA efficiency ch={ch} warp={wid}")

    aos_addrs, aos_mask = ctx.solution.warp_channel_byte_addrs(128, 8, 2, 1, layout="aos")
    aos_rep = analyzer.analyze_warp(aos_addrs, elem_bytes=4, active_mask=aos_mask)
    check.equal(aos_rep.sectors, 32, label="AoS C=8 sectors")
    check.allclose(aos_rep.sector_efficiency, 0.125, label="AoS C=8 sector efficiency")

    # Partial trailing warp: N=50, warp_id=1 -> 18 active lanes (items 32..49), 14 inactive.
    p_addrs, p_mask = ctx.solution.warp_channel_byte_addrs(50, 4, 0, 1, layout="soa")
    check.equal(p_mask, [lane < 18 for lane in range(32)], label="partial warp mask")
    check.equal(p_addrs[18:], [0] * 14, label="inactive lanes must have address 0")
    check.equal(p_addrs[:18], [(32 + lane) * 4 for lane in range(18)], label="active lane addresses")

    # Unaligned channel start: N=130 -> channel 1 starts at byte 520 (not 32 B aligned) -> 5 sectors.
    u_addrs, u_mask = ctx.solution.warp_channel_byte_addrs(130, 4, 1, 0, layout="soa")
    u_rep = analyzer.analyze_warp(u_addrs, elem_bytes=4, active_mask=u_mask)
    check.equal(u_rep.sectors, 5, label="misaligned channel 1 sectors")
    check.allclose(u_rep.sector_efficiency, 0.8, label="misaligned channel 1 efficiency")


@case("worked example (WebGPU): coalesced WGSL channel scaling in 1 dispatch", public=True, requires="webgpu")
def worked_example_gpu(ctx):
    x_soa = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=np.float32)
    scales = np.array([10.0, -1.0, 0.5], dtype=np.float32)
    expected = np.array([[10.0, 40.0], [-2.0, -5.0], [1.5, 3.0]], dtype=np.float32)

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.scale_channels_soa_wgsl(x_soa.copy(), scales.copy(), ctx=gpu_ctx)
        check_guard()
        check.that(
            isinstance(got, np.ndarray),
            f"scale_channels_soa_wgsl: expected np.ndarray, got {type(got).__name__}",
        )
        check.shape(got, expected.shape, label="scale_channels_soa_wgsl")
        check.allclose(got, expected, rtol=1e-5, atol=1e-6, label="scale_channels_soa_wgsl")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")


@case("aos_to_soa contiguity, non-square shapes, and input validation")
def aos_to_soa_checks(ctx):
    # Catches reshape_without_transpose mutant on non-square (N, C).
    x = ctx.randn(17, 5)
    got = ctx.solution.aos_to_soa(x.copy())
    check.that(got.flags["C_CONTIGUOUS"], "aos_to_soa: must return a C-contiguous array")
    check.that(got.dtype == np.float32, f"aos_to_soa: expected float32, got {got.dtype}")
    check.allclose(got, np.ascontiguousarray(x.T, dtype=np.float32), label="aos_to_soa(17, 5)")

    empty = ctx.solution.aos_to_soa(np.empty((0, 4), dtype=np.float32))
    check.shape(empty, (4, 0), label="aos_to_soa empty")

    check.raises(ValueError, ctx.solution.aos_to_soa, np.ones(8, dtype=np.float32), label="1-D input")
    check.raises(
        ValueError,
        ctx.solution.warp_channel_byte_addrs,
        32,
        4,
        4,
        0,
        label="channel out of range",
    )
    check.raises(
        ValueError,
        lambda: ctx.solution.warp_channel_byte_addrs(32, 4, 0, 0, layout="invalid"),
        label="bad layout",
    )


@case("warp_channel_byte_addrs respects elem_bytes and non-zero warp_id")
def custom_elem_bytes(ctx):
    # Catches missing_elem_bytes mutant.
    addrs_f16, mask_f16 = ctx.solution.warp_channel_byte_addrs(
        128, 4, 2, 1, layout="soa", elem_bytes=2
    )
    expected_f16 = [(2 * 128 + 32 + lane) * 2 for lane in range(32)]
    check.equal(addrs_f16, expected_f16, label="float16 SoA addresses")
    check.equal(mask_f16, [True] * 32, label="float16 mask")

    addrs_f64, mask_f64 = ctx.solution.warp_channel_byte_addrs(
        64, 3, 1, 0, layout="aos", elem_bytes=8, warp_size=16
    )
    expected_f64 = [(lane * 3 + 1) * 8 for lane in range(16)]
    check.equal(addrs_f64, expected_f64, label="float64 AoS addresses")
    check.equal(mask_f64, [True] * 16, label="float64 mask")


@case("WGSL channel scaling matches NumPy across non-multiple shapes", requires="webgpu")
def gpu_shapes(ctx):
    with GuardedWGPU() as gpu_ctx:
        for shape in [(1, 1), (1, 65), (17, 257), (8, 1025)]:
            x_soa = ctx.randn(*shape, scale=3.0)
            scales = ctx.randn(shape[0], scale=2.0)
            guard(ctx)
            got = ctx.solution.scale_channels_soa_wgsl(x_soa.copy(), scales.copy(), ctx=gpu_ctx)
            check_guard()
            expected = x_soa * scales[:, None]
            check.shape(got, expected.shape, label=f"shape {shape}")
            check.that(got.dtype == np.float32, f"expected float32, got {got.dtype}")
            check.allclose(got, expected, rtol=1e-5, atol=1e-6, label=f"scale_channels {shape}")


@case("WGSL channel scaling uses exactly 1 GPU dispatch and 1 readback", requires="webgpu")
def gpu_single_dispatch_cost(ctx):
    # Catches per_channel_dispatches and cpu_numpy_cheat mutants.
    x_soa = ctx.randn(16, 513, scale=2.0)
    scales = ctx.randn(16, scale=1.5)
    expected = x_soa * scales[:, None]

    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        got = ctx.solution.scale_channels_soa_wgsl(x_soa.copy(), scales.copy(), ctx=gpu_ctx)
        check_guard()
        check.allclose(got, expected, rtol=1e-5, atol=1e-6, label="scale_channels (16, 513)")
        check.cost(gpu_ctx.counters, "dispatches", exactly=1, unit="dispatches")
        check.cost(gpu_ctx.counters, "readbacks", exactly=1, unit="readbacks")


@case("empty arrays and invalid shapes in scale_channels_soa_wgsl", requires="webgpu")
def gpu_empty_and_validation(ctx):
    with GuardedWGPU() as gpu_ctx:
        guard(ctx)
        e1 = ctx.solution.scale_channels_soa_wgsl(
            np.empty((4, 0), dtype=np.float32), np.ones(4, dtype=np.float32), ctx=gpu_ctx
        )
        e2 = ctx.solution.scale_channels_soa_wgsl(
            np.empty((0, 8), dtype=np.float32), np.empty(0, dtype=np.float32), ctx=gpu_ctx
        )
        check_guard()
        check.shape(e1, (4, 0), label="empty items")
        check.shape(e2, (0, 8), label="empty channels")
        check.cost(gpu_ctx.counters, "dispatches", exactly=0, unit="dispatches")

    check.raises(
        ValueError,
        ctx.solution.scale_channels_soa_wgsl,
        np.ones((4, 8), dtype=np.float32),
        np.ones(3, dtype=np.float32),
        label="mismatched scales length",
    )
