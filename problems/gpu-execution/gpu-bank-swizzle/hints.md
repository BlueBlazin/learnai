In `Swizzle<B, M, S>`, which bit positions form the source bitfield that gets shifted right by `S` and XORed into the offset, and why does `s_shift >= b_bits` guarantee that `unswizzle` is identical to `swizzle`?

---

The source bitfield has width `b_bits` starting at bit `m_base + s_shift`, so its mask is `((1 << b_bits) - 1) << (m_base + s_shift)`. Shifting `(offset & mask)` right by `s_shift` moves it into bits `[m_base, m_base + b_bits - 1]`. Because `s_shift >= b_bits`, those target bits do not overlap the source bits, so `(swizzle(x) & mask) == (x & mask)` and XORing a second time cancels the shift cleanly.

---

The core implementation of `swizzle` and `unswizzle` is:

```python
def swizzle(offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    if offset < 0 or b_bits < 0 or m_base < 0 or s_shift < b_bits:
        raise ValueError("invalid swizzle parameters")
    mask = ((1 << b_bits) - 1) << (m_base + s_shift)
    return offset ^ ((offset & mask) >> s_shift)

def unswizzle(phys_offset: int, b_bits: int, m_base: int, s_shift: int) -> int:
    return swizzle(phys_offset, b_bits, m_base, s_shift)
```
