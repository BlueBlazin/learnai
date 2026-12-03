# BUG: _lower_fx_getitem slices an integer index to length 1 without squeezing that axis via reshape.
# ruff: noqa: F821
from typing import Any


def _lower_fx_getitem(
    graph: Graph,
    name: str,
    src_name: str,
    src_shape: tuple[int, ...],
    src_dtype: str,
    index: Any,
) -> tuple[str, tuple[int, ...]]:
    idx_tuple = index if isinstance(index, tuple) else (index,)
    non_none = sum(1 for item in idx_tuple if item is not None and item is not Ellipsis)
    expanded: list[Any] = []
    for item in idx_tuple:
        if item is Ellipsis:
            expanded.extend([slice(None)] * (len(src_shape) - non_none))
        else:
            expanded.append(item)
    while sum(1 for item in expanded if item is not None) < len(src_shape):
        expanded.append(slice(None))

    starts: list[int] = []
    stops: list[int] = []
    steps: list[int] = []
    sliced_shape: list[int] = []
    final_shape: list[int] = []
    need_slice = False
    need_reshape = False
    src_axis = 0

    for item in expanded:
        if item is None:
            final_shape.append(1)
            need_reshape = True
        elif isinstance(item, int):
            dim_size = src_shape[src_axis]
            pos = item if item >= 0 else dim_size + item
            starts.append(pos)
            stops.append(pos + 1)
            steps.append(1)
            sliced_shape.append(1)
            final_shape.append(1)
            need_slice = True
            src_axis += 1
        elif isinstance(item, slice):
            dim_size = src_shape[src_axis]
            st, sp, step = item.indices(dim_size)
            starts.append(st)
            stops.append(sp)
            steps.append(step)
            length = max(0, (sp - st + step - 1) // step)
            sliced_shape.append(length)
            final_shape.append(length)
            if st != 0 or sp != dim_size or step != 1:
                need_slice = True
            src_axis += 1
        else:
            raise GraphError(f"unsupported getitem index {item!r}")

    cur = src_name
    if need_slice:
        sl_name = f"{name}_slice" if need_reshape else name
        graph.add_node(
            sl_name,
            "slice",
            (cur,),
            {"starts": tuple(starts), "stops": tuple(stops), "steps": tuple(steps)},
            TensorType.contiguous(tuple(sliced_shape), src_dtype),
        )
        cur = sl_name
    if need_reshape or not need_slice:
        graph.add_node(
            name,
            "reshape",
            (cur,),
            {"shape": tuple(final_shape)},
            TensorType.contiguous(tuple(final_shape), src_dtype),
        )
        cur = name
    return cur, tuple(final_shape)
