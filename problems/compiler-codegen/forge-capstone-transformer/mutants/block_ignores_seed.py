# BUG: build_transformer_block does not call torch.manual_seed(seed), making constructed blocks non-deterministic.
# ruff: noqa: F821


def build_transformer_block(
    dim=64,
    n_heads=4,
    n_kv_heads=2,
    hidden_dim=192,
    max_seq_len=256,
    seed=0,
):
    block = PreNormGQABlock(
        dim=dim,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        hidden_dim=hidden_dim,
        max_seq_len=max_seq_len,
    )
    block.eval()
    return block
