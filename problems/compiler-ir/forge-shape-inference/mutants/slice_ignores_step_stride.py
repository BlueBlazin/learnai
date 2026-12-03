# BUG: infer_view_type keeps input strides unchanged on slice instead of multiplying each stride by its step.
# ruff: noqa: F821
import math
from typing import Any


def infer_view_type(in_type: TensorType, op: str, attrs: dict[str, Any]) -> TensorType:
    shape = in_type.shape
    strides = in_type.strides
    dtype = in_type.dtype

    if op == "reshape":
        raw = list(attrs["shape"])
        neg_indices = [i for i, d in enumerate(raw) if d < 0]
        if len(neg_indices) > 1 or any(d < -1 for d in raw):
            raise ShapeError(f"invalid reshape target {tuple(raw)}")
        in_numel = in_type.numel
        if neg_indices:
            known = math.prod(d for d in raw if d != -1)
            if known == 0 or in_numel % known != 0:
                raise ShapeError(f"cannot reshape {shape} to {tuple(raw)}")
            raw[neg_indices[0]] = in_numel // known
        target = tuple(int(d) for d in raw)
        if math.prod(target) != in_numel:
            raise ShapeError(f"cannot reshape {shape} ({in_numel}) to {target}")
        return TensorType.contiguous(target, dtype)

    if op == "permute":
        raw_dims = attrs["dims"]
        ndim = len(shape)
        if len(raw_dims) != ndim:
            raise ShapeError(f"permute dims {raw_dims} do not match rank {ndim}")
        dims = tuple(d if d >= 0 else ndim + d for d in raw_dims)
        if sorted(dims) != list(range(ndim)):
            raise ShapeError(f"permute dims {raw_dims} are not a valid permutation")
        return TensorType(
            shape=tuple(shape[d] for d in dims),
            strides=tuple(strides[d] for d in dims),
            dtype=dtype,
        )

    if op == "slice":
        starts = attrs["starts"]
        stops = attrs["stops"]
        steps = attrs["steps"]
        ndim = len(shape)
        if not (len(starts) == len(stops) == len(steps) == ndim):
            raise ShapeError(f"slice spec rank mismatch for shape {shape}")
        out_shape: list[int] = []
        out_strides: list[int] = []
        for dim_sz, st, sp, step, stride in zip(shape, starts, stops, steps, strides):
            if step <= 0:
                raise ShapeError(f"slice step must be positive, got {step}")
            s_norm, e_norm, step_norm = slice(st, sp, step).indices(dim_sz)
            length = max(0, (e_norm - s_norm + step_norm - 1) // step_norm)
            out_shape.append(length)
            out_strides.append(stride)
        return TensorType(tuple(out_shape), tuple(out_strides), dtype)

    if op == "expand":
        raw = tuple(attrs["shape"])
        if len(raw) < len(shape):
            raise ShapeError(f"expand target {raw} has lower rank than {shape}")
        pad = len(raw) - len(shape)
        out_shape = []
        out_strides = []
        for i, target_d in enumerate(raw):
            if i < pad:
                if target_d < 0:
                    raise ShapeError(f"cannot use -1 for prepended expand dim in {raw}")
                out_shape.append(int(target_d))
                out_strides.append(0)
            else:
                src_d = shape[i - pad]
                src_st = strides[i - pad]
                if target_d == -1 or target_d == src_d:
                    out_shape.append(src_d)
                    out_strides.append(src_st)
                elif src_d == 1:
                    out_shape.append(int(target_d))
                    out_strides.append(0)
                else:
                    raise ShapeError(f"cannot expand dim {src_d} to {target_d}")
        return TensorType(tuple(out_shape), tuple(out_strides), dtype)

    raise ShapeError(f"unsupported view op {op!r}")
