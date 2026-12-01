# BUG: Tensor.detach clones self.data instead of sharing underlying storage and version counter.


class Tensor:
    def detach(self):
        return Tensor(self.data.clone(), requires_grad=False)
