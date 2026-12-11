import torch
import torch.nn as nn
from .rope_embedding import precompute_rope_angles, apply_rope
from .sdpa_attention import causal_sdpa
import modules.config as config

class MultiQueryCausalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, max_seq_len=config.MAX_SEQ_LEN):
        super().__init__()
        self.embed_dim = embed_dim
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = self.embed_dim // self.num_heads

        self.linear_q = nn.Linear(embed_dim, embed_dim)
        self.linear_k = nn.Linear(embed_dim, self.head_dim)
        self.linear_v = nn.Linear(embed_dim, self.head_dim)
        self.linear_out = nn.Linear(embed_dim, embed_dim)

        self.max_seq_len = max_seq_len
        self.register_buffer(
            "rope_angles",
            precompute_rope_angles(self.max_seq_len, self.head_dim),
            persistent=False,
        )

    def split_heads(self, x, batch_size, num_heads):
        x = x.view(batch_size, -1, num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(self, x, kv_cache=None):
        batch_size, seq_length, _ = x.size()

        q = self.linear_q(x)
        k = self.linear_k(x)
        v = self.linear_v(x)

        q = self.split_heads(q, batch_size, self.num_heads) # B, num_heads, seq_length, head_dim
        k = self.split_heads(k, batch_size, 1) # B, 1, seq_length, head_dim
        v = self.split_heads(v, batch_size, 1)  # B, 1, seq_length, head_dim

        past_len = kv_cache[0].size(2) if kv_cache is not None else 0
        q = apply_rope(q, self.rope_angles, offset=past_len)
        k = apply_rope(k, self.rope_angles, offset=past_len)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv_cache = (k, v)

        # SDPA shares the single KV head
        output = causal_sdpa(q, k, v) # B, num_heads, seq_length, head_dim
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_length, self.embed_dim)

        return self.linear_out(output), new_kv_cache
    