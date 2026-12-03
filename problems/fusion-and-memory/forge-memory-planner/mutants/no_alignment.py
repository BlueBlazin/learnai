# BUG: align_up returns nbytes unchanged without rounding up to a multiple of align.


def align_up(nbytes: int, align: int = 256) -> int:
    if nbytes < 0 or align <= 0:
        raise ValueError(f"invalid align_up({nbytes}, {align})")
    return nbytes
