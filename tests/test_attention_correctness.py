"""Run with: python -m unittest discover -s tests -v"""

import unittest

import torch

from modules.attention.CausalSelfAttentionWithKvCache import CausalSelfAttentionWithKvCache
from modules.attention.GroupedQueryAttention import GroupedQueryAttention
from modules.attention.MultiQueryCausalAttention import MultiQueryCausalAttention
from modules.transformer.gpt_clone import GPTClone


ATTENTION_VARIANTS = (
    ("mha", CausalSelfAttentionWithKvCache),
    ("gqa", GroupedQueryAttention),
    ("mqa", MultiQueryCausalAttention),
)
VOCAB_SIZE = 32


class AttentionCorrectnessTests(unittest.TestCase):
    def make_model(self, attention_module):
        # Reproducible, small CPU models; no trained checkpoints are needed.
        torch.manual_seed(42)
        return GPTClone(
            vocab_size=VOCAB_SIZE,
            embed_dim=48,
            num_heads=6,
            num_layers=2,
            attention_module=attention_module,
            mlp_ratio=2,
        ).eval()

    def assert_cached_matches_full_sequence(self, chunk_sizes):
        for name, attention_module in ATTENTION_VARIANTS:
            for batch_size in (1, 2):
                with self.subTest(attention=name, batch_size=batch_size):
                    model = self.make_model(attention_module)
                    tokens = torch.randint(VOCAB_SIZE, (batch_size, sum(chunk_sizes)))

                    with torch.no_grad():
                        full_logits, _ = model(tokens)

                        kv_cache = model.allocate_kv_cache(
                            batch_size, sum(chunk_sizes), torch.float32, "cpu",
                        )
                        cached_logits = []
                        start = 0
                        for chunk_size in chunk_sizes:
                            chunk = tokens[:, start : start + chunk_size]
                            logits, kv_cache = model(chunk, kv_cache)
                            cached_logits.append(logits)
                            start += chunk_size

                    # Compare every position's scores, allowing small rounding differences.
                    torch.testing.assert_close(
                        torch.cat(cached_logits, dim=1),
                        full_logits,
                        rtol=1e-5,
                        atol=1e-6,
                    )

    def test_single_token_decoding_matches_full_sequence(self):
        """New tokens must keep their positions after a three-token prompt."""
        self.assert_cached_matches_full_sequence((3,) + (1,) * 9)

    def test_cached_chunks_match_full_sequence(self):
        """Multi-token chunks must use the correct positions and causal mask."""
        self.assert_cached_matches_full_sequence((3, 2, 4, 3))

    def test_future_tokens_do_not_change_earlier_logits(self):
        """Future tokens must be hidden, both with and without a cached prefix."""
        for name, attention_module in ATTENTION_VARIANTS:
            for batch_size in (1, 2):
                for prefix_length in (0, 3):
                    with self.subTest(
                        attention=name,
                        batch_size=batch_size,
                        cached_prefix_length=prefix_length,
                    ):
                        model = self.make_model(attention_module)
                        tokens = torch.randint(VOCAB_SIZE, (batch_size, 12))
                        changed_tokens = tokens.clone()
                        changed_tokens[:, -2:] = (changed_tokens[:, -2:] + 1) % VOCAB_SIZE

                        def prefix_cache():
                            # the cache is updated in place, so each continuation gets its own
                            if not prefix_length:
                                return None
                            cache = model.allocate_kv_cache(batch_size, 12, torch.float32, "cpu")
                            model(tokens[:, :prefix_length], cache)
                            return cache

                        with torch.no_grad():
                            original_logits, _ = model(tokens[:, prefix_length:], prefix_cache())
                            changed_logits, _ = model(changed_tokens[:, prefix_length:], prefix_cache())

                        # Only the last two tokens changed, so all earlier scores must agree.
                        torch.testing.assert_close(
                            original_logits[:, :-2],
                            changed_logits[:, :-2],
                            rtol=1e-5,
                            atol=1e-6,
                        )


    def test_last_only_matches_last_position_of_full_logits(self):
        model = self.make_model(GroupedQueryAttention)
        tokens = torch.randint(VOCAB_SIZE, (2, 10))
        with torch.no_grad():
            full_logits, _ = model(tokens)
            last_logits, _ = model(tokens, last_only=True)
        self.assertEqual(last_logits.shape, (2, 1, VOCAB_SIZE))
        torch.testing.assert_close(last_logits, full_logits[:, -1:], rtol=1e-5, atol=1e-6)

    def test_cache_rejects_tokens_past_max_len(self):
        model = self.make_model(GroupedQueryAttention)
        kv_cache = model.allocate_kv_cache(1, 4, torch.float32, "cpu")
        with torch.no_grad():
            model(torch.zeros((1, 4), dtype=torch.long), kv_cache)
            with self.assertRaises(ValueError):
                model(torch.zeros((1, 1), dtype=torch.long), kv_cache)


if __name__ == "__main__":
    unittest.main()
