import mlx.core as mx


def one_hot_rows(ids: mx.array, V: int) -> mx.array:
    """One row of zeros per id, with a 1 at that id's column.

    ids: int32, shape (B,), with 0 <= ids[b] < V.
    V: the number of columns, a positive Python int.
    Returns float32, shape (B, V), with out[b, ids[b]] = 1 and 0 elsewhere.
    Do not call the framework's built-in one_hot.
    """
    # Subgoal 1: allocate a float32 array of zeros with shape (B, V).
    # Subgoal 2: give ids a trailing size-1 axis and write mx.array(1.0) with mx.put_along_axis.
    raise NotImplementedError


def token_counts(ids: mx.array, V: int) -> mx.array:
    """How many times each token occurs in each row.

    ids: int32, shape (B, T), with 0 <= ids[b, t] < V.
    V: the vocabulary size, a positive Python int.
    Returns an integer tensor, shape (B, V); out[b, v] is the number of t with
    ids[b, t] == v, so a repeated token counts every time.
    """
    # Subgoal 1: allocate an integer (B, V) zeros array and accumulate 1 with .at[rows, ids].add(1).
    raise NotImplementedError


def write_at(x: mx.array, idx: mx.array, values: mx.array) -> mx.array:
    """A copy of x with K entries of every row replaced.

    x: float32, shape (B, V). It must not be changed.
    idx: int32, shape (B, K), with 0 <= idx[b, k] < V and no repeats within a row.
    values: float32, shape (B, K).
    Returns float32, shape (B, V), with out[b, idx[b, k]] = values[b, k] and
    out[b, v] = x[b, v] for every column v that row b of idx does not name.
    """
    raise NotImplementedError
