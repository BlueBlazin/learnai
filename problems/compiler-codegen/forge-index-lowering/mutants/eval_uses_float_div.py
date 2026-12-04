# BUG: eval_index_expr uses Python float division (/) instead of integer floor division (//).
# ruff: noqa: F821


def eval_index_expr(expr: str, idx: int, linear_var: str = "idx") -> int:
    py_expr = re.sub(r"\b(\d+)u\b", r"\1", expr)
    tree = ast.parse(py_expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name) and node.id == linear_var:
            return int(idx)
        if isinstance(node, ast.BinOp):
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                return lv / rv
            if isinstance(node.op, ast.Mod):
                return lv % rv
        raise ValueError(f"unsupported index AST node: {ast.dump(node)}")

    return int(_eval(tree))
