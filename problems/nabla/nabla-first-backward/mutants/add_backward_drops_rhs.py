# BUG: AddBackward.apply drops the second operand's gradient by returning (grad, None).
# ruff: noqa: F821
class AddBackward(Node):
    def apply(self, grad):
        return (grad, None)
