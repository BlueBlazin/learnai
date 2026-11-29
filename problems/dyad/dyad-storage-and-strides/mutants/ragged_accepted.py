# BUG: the shape is taken from the first element at each depth and the other elements are never checked against it, so ragged nesting is accepted.
def _flatten_nested(data):
    if not isinstance(data, (list, tuple)):
        return (), [data]
    inner, flat = (), []
    for position, child in enumerate(data):
        shape, values = _flatten_nested(child)
        if position == 0:
            inner = shape
        flat.extend(values)
    return (len(data), *inner), flat
