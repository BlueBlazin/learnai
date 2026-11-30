Look at what `array.array` does by itself. `array.array("f", [0.1])[0]` is already `0.10000000149011612`, and `array.array("q", [1.7])` raises `TypeError`. The array handles the width of a value and refuses a value of the wrong kind.

---

So the kind has to be right before the value reaches the array. `dtype.python_type` is the function that makes it right, and `upload` and `write` both need it. In `write` you have a buffer and no dtype: `_PYTHON_TYPE` maps the buffer's `typecode` to the same function.

---

On the way out, print `list(array.array("B", [True, False]))`. The array gave back integers. `download` and `read` need a conversion in the other direction, and the table that served `write` serves here too.

---

`Storage` holds no logic about memory. Its constructor makes one call to the device, `allocate` or `upload`, and keeps what comes back. `tolist()` makes one call too. If you find yourself writing `self.buffer[...]` or `len(self.buffer)` in `Storage`, that code belongs to the device.
