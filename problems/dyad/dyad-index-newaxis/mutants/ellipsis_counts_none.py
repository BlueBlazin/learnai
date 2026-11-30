# BUG: `...` is taken to stand for ndim minus the number of other index items, so a None beside it is counted as if it named an axis.
class Tensor:
    def _getitem_new_axes(self, index):
        named = sum(1 for item in index if item is not None and item is not Ellipsis)
        if named > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        # Widen self first, with one axis of size 1 per None. Every item then has an
        # axis of the widened view, and what is left to do is an index of integers and
        # slices: ":" for each None and for each axis that "..." covers.
        shape, strides, plain = [], [], []
        d = 0  # the next axis of self that an index item consumes
        expanded = False
        for item in index:
            if item is None:
                shape.append(1)
                strides.append(self.shape[d] * self._strides[d] if d < self.ndim else 1)
                plain.append(slice(None))
            elif item is Ellipsis:
                skipped = (
                    0 if expanded else max(self.ndim - (len(index) - index.count(Ellipsis)), 0)
                )
                shape.extend(self.shape[d : d + skipped])
                strides.extend(self._strides[d : d + skipped])
                plain.extend([slice(None)] * skipped)
                d += skipped
                expanded = True
            else:
                shape.append(self.shape[d])
                strides.append(self._strides[d])
                plain.append(item)
                d += 1
        shape.extend(self.shape[d:])
        strides.extend(self._strides[d:])
        return self._make_view(shape, strides, self._offset)[tuple(plain)]
