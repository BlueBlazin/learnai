"""The kit: supporting objects that problems hand to solutions.

    from learnai.kit import TinyLM

Kit objects are small and meant to be read. Anything with instrumentation exposes a
``counters`` attribute for the cost judge.

    models       TinyLM, KVCache, draft_target_pair, LayeredLM, LayerCache, RecurrentLM,
                 RecurrentState, TinyMoE, CountingExperts, moe_route_ref, moe_dense_ref,
                 TinyEncoder, CountingScorer, TinyDSA, CountingKV, index_types,
                 BlockDenoiser, DenoiserCache, DeltaMemory
    guarding     Guarded, guard, check_guard (a counting object the solution cannot
                 look inside)
    weights      DecoderConfig, decoder_params, layer_params, decoder_forward_ref,
                 decoder_block_ref, decoder_hidden_ref,
                 GDNConfig, gdn_params, gdn_gates_ref, gdn_step_ref, gdn_layer_ref,
                 HybridConfig, hybrid_params, hybrid_forward_ref, hybrid_block_ref,
                 gated_attention_ref,
                 mtp_params, mtp_layer_params, mtp_draft_ref
    tensor ops   ops (softmax, rms_norm, rope, attention, swiglu, sampler filters,
                 softplus, l2norm, causal_conv1d, partial_rope, gated_delta_layer,
                 eb_accept)
    text         ToyVocab, CharDFA, DEAD, TokenConstraint, DFAConstraint, Grammar
    serving      SimModel, SimEngine, CostModel, SimRequest, workloads, ScriptedLM,
                 SimCluster, Replica, Outcome, ClusterMetrics, ClusterError
    agents       ScriptedChatModel, ScriptedTool, reply, tool_call, assemble,
                 ChatProtocolError, ScriptExhausted
    devices      SimDevices, OutOfDeviceMemory
    retrieval    vectors (clustered, queries_near, exact_topk, recall, CountingDistance)
    real models  RealModel, RealLM, RealConfig, Weights, SafetensorsFile, ByteLevelBPE,
                 dequantize, unpack_codes, bf16_to_f32, SMALL, LARGE_8BIT,
                 RealHybrid, RealHybridLM, checkpoint_layout, QWEN35
    files        CountingFile
    numbers      logit_kl
    MLX          MLXTinyLM, EvalSpy, TraceCounter, mlx_memory, pending_ops, watch_load,
                 LazyClock
    dyad         dyadcheck (a learner's tensor library against PyTorch on values and
                 layout, and the opaque and counting devices; a module, not a name:
                 ``from learnai.kit import dyadcheck``)
    CUDA on CPU  SyncSpy, DeviceSpy, FakeDevice, RealDevice, OOMModel, FakeCudaGraph,
                 CompileCounter, TransferSpy, tritonshim
    GPU & WGSL   gpumodel (CacheLineAnalyzer, BankConflictAnalyzer, GPUSpec,
                 OccupancyModel, RooflineModel), wgpukit (WGPUContext, WGPUBuffer,
                 webgpu_available, get_context, dispatch_wgsl, time_wgsl,
                 compare_kernels, pack_uniforms, pack_u32, pack_struct)

The MLX names need the ``mlx`` extra and are imported on first use, so the kit itself
imports on any machine. The CUDA tools work on CPU tensors and import torch on first
use. ``wgpukit`` imports ``wgpu`` lazily on first GPU use. Real-model objects need only
numpy plus the downloaded asset.
"""

from typing import Any

from learnai.kit import gpumodel, ops, tritonshim, vectors, wgpukit, workloads
from learnai.kit.bpe import ByteLevelBPE
from learnai.kit.chatmodel import (
    ChatProtocolError,
    ScriptedChatModel,
    ScriptedTool,
    ScriptExhausted,
    assemble,
    reply,
    tool_call,
)
from learnai.kit.constraint import DFAConstraint, TokenConstraint
from learnai.kit.counters import Counters
from learnai.kit.cudatools import (
    CompileCounter,
    DeviceSpy,
    FakeCudaGraph,
    FakeDevice,
    OOMModel,
    RealDevice,
    SyncSpy,
    TransferSpy,
)
from learnai.kit.decoder import (
    DecoderConfig,
    decoder_block_ref,
    decoder_forward_ref,
    decoder_hidden_ref,
    decoder_params,
    layer_params,
)
from learnai.kit.deltamemory import DeltaMemory
from learnai.kit.dfa import DEAD, CharDFA
from learnai.kit.diffusion import BlockDenoiser, DenoiserCache
from learnai.kit.draft import draft_target_pair
from learnai.kit.encoder import CountingScorer, TinyEncoder
from learnai.kit.gdn import GDNConfig, gdn_gates_ref, gdn_layer_ref, gdn_params, gdn_step_ref
from learnai.kit.gpumodel import (
    BankConflictAnalyzer,
    BankReport,
    CacheLineAnalyzer,
    CoalescingReport,
    CoalescingSummary,
    GPUSpec,
    OccupancyModel,
    OccupancyReport,
    RooflineModel,
    RooflineReport,
)
from learnai.kit.grammar import Chars, Grammar, Ref
from learnai.kit.guarded import Guarded, check_guard, guard
from learnai.kit.hybrid import (
    HybridConfig,
    gated_attention_ref,
    hybrid_block_ref,
    hybrid_forward_ref,
    hybrid_params,
)
from learnai.kit.layeredlm import LayerCache, LayeredLM
from learnai.kit.metrics import logit_kl
from learnai.kit.mlxtools import (
    CountingFile,
    EvalSpy,
    LazyClock,
    TraceCounter,
    mlx_memory,
    pending_ops,
    watch_load,
)
from learnai.kit.moe import CountingExperts, TinyMoE, moe_dense_ref, moe_route_ref
from learnai.kit.mtp import mtp_draft_ref, mtp_layer_params, mtp_params
from learnai.kit.realhybrid import RealHybrid, RealHybridLM, checkpoint_layout
from learnai.kit.realmodel import (
    LARGE_8BIT,
    QWEN35,
    SMALL,
    RealConfig,
    RealLM,
    RealModel,
    Weights,
    dequantize,
    unpack_codes,
)
from learnai.kit.recurrent import RecurrentLM, RecurrentState
from learnai.kit.safetensors import SafetensorsFile, bf16_to_f32
from learnai.kit.scriptedlm import ScriptedLM, ScriptedStream, StreamRecord
from learnai.kit.simcluster import ClusterError, ClusterMetrics, Outcome, Replica, SimCluster
from learnai.kit.simdevices import OutOfDeviceMemory, SimDevices
from learnai.kit.simengine import (
    STEP_DONE_PRIORITY,
    CostModel,
    OutOfBlocks,
    ProtocolViolation,
    SimEngine,
    StepResult,
)
from learnai.kit.simmodel import SimModel
from learnai.kit.sparse import CountingKV, TinyDSA, index_types
from learnai.kit.tinylm import KVCache, TinyLM
from learnai.kit.vocab import ToyVocab
from learnai.kit.wgpukit import (
    WGPUBuffer,
    WGPUContext,
    compare_kernels,
    dispatch_wgsl,
    get_context,
    pack_struct,
    pack_u32,
    pack_uniforms,
    pack_uniforms_fmt,
    time_wgsl,
    webgpu_available,
)
from learnai.kit.workloads import SimRequest


def __getattr__(name: str) -> Any:
    # MLXTinyLM subclasses mlx.nn.Module, so its module cannot be imported without MLX.
    if name == "MLXTinyLM":
        from learnai.kit.mlxlm import MLXTinyLM

        return MLXTinyLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEAD",
    "LARGE_8BIT",
    "QWEN35",
    "SMALL",
    "STEP_DONE_PRIORITY",
    "BankConflictAnalyzer",
    "BankReport",
    "BlockDenoiser",
    "ByteLevelBPE",
    "CacheLineAnalyzer",
    "CharDFA",
    "Chars",
    "ChatProtocolError",
    "ClusterError",
    "ClusterMetrics",
    "CoalescingReport",
    "CoalescingSummary",
    "CompileCounter",
    "CostModel",
    "Counters",
    "CountingExperts",
    "CountingFile",
    "CountingKV",
    "CountingScorer",
    "DFAConstraint",
    "DecoderConfig",
    "DeltaMemory",
    "DenoiserCache",
    "DeviceSpy",
    "EvalSpy",
    "FakeCudaGraph",
    "FakeDevice",
    "GDNConfig",
    "GPUSpec",
    "Grammar",
    "Guarded",
    "HybridConfig",
    "KVCache",
    "LayerCache",
    "LayeredLM",
    "LazyClock",
    "MLXTinyLM",
    "OOMModel",
    "OccupancyModel",
    "OccupancyReport",
    "OutOfBlocks",
    "OutOfDeviceMemory",
    "Outcome",
    "ProtocolViolation",
    "RealConfig",
    "RealDevice",
    "RealHybrid",
    "RealHybridLM",
    "RealLM",
    "RealModel",
    "RecurrentLM",
    "RecurrentState",
    "Ref",
    "Replica",
    "RooflineModel",
    "RooflineReport",
    "SafetensorsFile",
    "ScriptExhausted",
    "ScriptedChatModel",
    "ScriptedLM",
    "ScriptedStream",
    "ScriptedTool",
    "SimCluster",
    "SimDevices",
    "SimEngine",
    "SimModel",
    "SimRequest",
    "StepResult",
    "StreamRecord",
    "SyncSpy",
    "TinyDSA",
    "TinyEncoder",
    "TinyLM",
    "TinyMoE",
    "TokenConstraint",
    "ToyVocab",
    "TraceCounter",
    "TransferSpy",
    "WGPUBuffer",
    "WGPUContext",
    "Weights",
    "assemble",
    "bf16_to_f32",
    "check_guard",
    "checkpoint_layout",
    "compare_kernels",
    "decoder_block_ref",
    "decoder_forward_ref",
    "decoder_hidden_ref",
    "decoder_params",
    "dequantize",
    "dispatch_wgsl",
    "draft_target_pair",
    "gated_attention_ref",
    "gdn_gates_ref",
    "gdn_layer_ref",
    "gdn_params",
    "gdn_step_ref",
    "get_context",
    "gpumodel",
    "guard",
    "hybrid_block_ref",
    "hybrid_forward_ref",
    "hybrid_params",
    "index_types",
    "layer_params",
    "logit_kl",
    "mlx_memory",
    "moe_dense_ref",
    "moe_route_ref",
    "mtp_draft_ref",
    "mtp_layer_params",
    "mtp_params",
    "ops",
    "pack_struct",
    "pack_u32",
    "pack_uniforms",
    "pack_uniforms_fmt",
    "pending_ops",
    "reply",
    "time_wgsl",
    "tool_call",
    "tritonshim",
    "unpack_codes",
    "vectors",
    "watch_load",
    "webgpu_available",
    "wgpukit",
    "workloads",
]
