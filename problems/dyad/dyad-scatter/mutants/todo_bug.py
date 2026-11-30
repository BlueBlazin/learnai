# BUG: TODO(author): one line on the bug. Keep only the definitions the bug changes; they are put over the reference by name.
class Tensor:
    def scatter_(self, dim, index, src):
        """Write ``src`` into ``self`` at the places ``index`` names along ``dim``, in place.

        For three axes and ``dim == 1``: ``self[i][index[i][j][k]][k] = src[i][j][k]``
        for every element of ``index``. ``src`` is a tensor or a Python number.
        Where two elements of ``index`` name one element of ``self``, one of the
        values stays. Returns ``self``. This is
        ``_scatter("put", self, dim, index, src)``, which has the rest of the contract.
        """
        raise NotImplementedError
