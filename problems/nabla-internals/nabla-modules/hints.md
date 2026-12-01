Start with `Parameter(Tensor)`. Unwrap `data.data` if `data` is already a `Tensor` (so even a non-leaf tensor becomes a clean leaf `Parameter` with `grad_fn=None`), and call `super().__init__(raw, requires_grad=requires_grad)` with default `requires_grad=True`.

---

In `Module.__init__`, use `object.__setattr__` to create `_parameters` and `_modules` as empty dicts so you do not trigger your custom `__setattr__` before the dicts exist. In `Module.__setattr__`, look up `_parameters` and `_modules` from `self.__dict__` with `.get(...)`: raise `AttributeError` if someone assigns a `Parameter` or `Module` while those dicts are `None`, register into the matching dict while popping from the other, and for any other value check whether `name` is already registered in `_parameters` or `_modules` (allowing only `None`, otherwise raising `TypeError`).

---

For `named_parameters(self, prefix="", _seen=None)`, create `_seen = set()` on the outermost call, yield direct `(name, param)` entries from `self._parameters` first (skipping `None` and already-seen params, adding each yielded param to `_seen`), and then recurse into `self._modules` passing the dotted child prefix and the same `_seen` set. `parameters()`, `zero_grad()`, and `to(target)` all build directly on `named_parameters()` / `parameters()`.

---

In `Linear.__init__`, draw weights of shape `(out_features, in_features)` (and optional bias of shape `(out_features,)`) from `uniform(-bound, bound)` with `bound = 1.0 / math.sqrt(in_features)` using `generator` (defaulting to `random.Random(0)`), and compute `x @ self.weight.mT` (+ `self.bias`) in `forward`. In `Embedding.__init__`, draw `(num_embeddings, embedding_dim)` from `gauss(0.0, 1.0)` and index `self.weight[indices]` in `forward`.
