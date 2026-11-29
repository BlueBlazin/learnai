# BUG: tolist treats the tensor as its storage: it downloads the buffer and cuts the first numel() values into the shape, which is right only for a contiguous tensor at offset 0.
class Tensor:
    def tolist(self):
        flat = self._storage.tolist()[: self.numel()]

        def cut(values, shape):
            if not shape:
                return values[0]
            step = len(values) // shape[0] if shape[0] else 0
            return [cut(values[i * step : (i + 1) * step], shape[1:]) for i in range(shape[0])]

        return cut(flat, self.shape)
