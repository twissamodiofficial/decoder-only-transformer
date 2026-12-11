import torch


class KVCache:
    """Preallocated K/V buffers for one layer; new tokens are written in place."""

    def __init__(self, batch_size, num_kv_heads, max_len, head_dim, dtype, device):
        shape = (batch_size, num_kv_heads, max_len, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        self.length = 0

    def update(self, k, v):
        """Write new K/V after the cached tokens; return views of everything cached so far."""
        start, end = self.length, self.length + k.size(2)
        if end > self.k.size(2):
            raise ValueError(f"KV cache full: {end} tokens > max_len {self.k.size(2)}")
        self.k[:, :, start:end] = k
        self.v[:, :, start:end] = v
        self.length = end
        return self.k[:, :, :end], self.v[:, :, :end]
