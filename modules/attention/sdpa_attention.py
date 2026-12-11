import torch
import torch.nn.functional as F


def causal_sdpa(q, k, v):
    """Causal attention with PyTorch's fused SDPA.

    q: (B, num_heads, q_len, head_dim); k, v: (B, num_kv_heads, kv_len, head_dim).
    enable_gqa shares each KV head across its query-head group without copying.
    """
    q_len, kv_len = q.size(2), k.size(2)
    enable_gqa = q.size(1) != k.size(1)

    if q_len == 1:  # decode: attend to the whole cache
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa)

    if q_len == kv_len:  # no cache
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # chunk on top of a cache: is_causal is top-left aligned, so build a bottom-right mask
    mask = torch.ones(q_len, kv_len, dtype=torch.bool, device=q.device).tril(diagonal=kv_len - q_len)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
