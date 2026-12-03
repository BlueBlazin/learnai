# BUG: ShapeEnv.require_equal checks hints but forgets to emit equality guards (s == k and s1 == s2).
# ruff: noqa: F821


class ShapeEnv:
    def require_equal(self, a: int | SymDim, b: int | SymDim) -> int | SymDim:
        a_conc = a if isinstance(a, int) else (a.const if a.is_concrete else None)
        b_conc = b if isinstance(b, int) else (b.const if b.is_concrete else None)
        if a_conc is not None and b_conc is not None:
            if a_conc != b_conc:
                raise ShapeError(f"dimension mismatch: {a_conc} != {b_conc}")
            return a_conc
        if a_conc is not None and isinstance(b, SymDim):
            val = b.eval(self.hints)
            if val != a_conc:
                raise ShapeError(f"symbolic dim {b}={val} != {a_conc}")
            return a_conc
        if b_conc is not None and isinstance(a, SymDim):
            return self.require_equal(b, a)
        assert isinstance(a, SymDim) and isinstance(b, SymDim)
        if a == b:
            return a
        va, vb = a.eval(self.hints), b.eval(self.hints)
        if va != vb:
            raise ShapeError(f"symbolic dim mismatch: {a}={va} vs {b}={vb}")
        return a
