"""Attention variants: one place for each variant's class and checkpoint folder."""

import functools

from modules.attention.CausalSelfAttentionWithKvCache import CausalSelfAttentionWithKvCache
from modules.attention.GroupedQueryAttention import GroupedQueryAttention
from modules.attention.MultiQueryCausalAttention import MultiQueryCausalAttention

ATTENTION_MODULES = {
    "mha": CausalSelfAttentionWithKvCache,
    "gqa": GroupedQueryAttention,  # 2 KV heads (config.NUM_KV_HEADS)
    "gqa3": functools.partial(GroupedQueryAttention, num_kv_heads=3),
    "mqa": MultiQueryCausalAttention,
}
CHECKPOINT_DIRS = {name: f"checkpoints/{name}" for name in ATTENTION_MODULES}
BEST_CHECKPOINTS = {name: f"{CHECKPOINT_DIRS[name]}/best.pt" for name in ATTENTION_MODULES}
