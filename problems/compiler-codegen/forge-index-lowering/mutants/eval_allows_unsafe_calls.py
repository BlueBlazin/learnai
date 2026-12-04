# BUG: eval_index_expr uses Python eval() without AST validation, failing to reject function calls.
# ruff: noqa: F821


def eval_index_expr(expr: str, idx: int, linear_var: str = "idx") -> int:
    py_expr = re.sub(r"\b(\d+)u\b", r"\1", expr).replace("/", "//")
    return int(eval(py_expr, {"__builtins__": {"abs": abs}}, {linear_var: int(idx)}))
