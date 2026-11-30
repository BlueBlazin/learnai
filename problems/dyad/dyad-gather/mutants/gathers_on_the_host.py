# BUG: gather reads the elements one at a time on the host and writes them one at a time, where one take kernel call does the work on the device.
# ruff: noqa: F821
class Tensor:
    def gather(self, dim, index):
        _check_tensor(index, "gather(): argument 'index'")
        device = _common_device(self, index)
        dim = _normalize_dim(dim, self.ndim)
        out = zeros(index.shape, dtype=self.dtype, device=device)
        if index.numel() > 0:
            positions = _positions_along(self, dim, index, "index")
            for k, p in enumerate(positions.reshape(-1).tolist()):
                device.write(out._storage.buffer, k, device.read(self._storage.buffer, p))
        return out
