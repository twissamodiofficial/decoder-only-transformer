"""Benchmark protocol checks; no checkpoints, W&B connection, or GPU required."""

import contextlib
import io
import itertools
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from modules.inference import benchmark_inference as benchmark


class BenchmarkTests(unittest.TestCase):
    def test_phase_timing_includes_first_prediction_and_99_decode_steps(self):
        events = []
        prompt = torch.ones((1, 10), dtype=torch.long)
        times = iter((10.0, 10.25, 12.25))

        cache = object()

        def model(tokens, kv_cache, last_only=False):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(last_only)
            events.append(("model", tokens.shape[1], kv_cache is cache))
            return torch.zeros((*tokens.shape, 2)), kv_cache

        def allocate_kv_cache(batch, max_len, dtype, device):
            self.assertEqual((batch, max_len), (1, 109))  # prompt 10 + 99 decode inputs
            return cache

        model.allocate_kv_cache = allocate_kv_cache

        def clock():
            events.append(("clock",))
            return next(times)

        with patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append(("sync",))):
            with patch.object(benchmark.time, "perf_counter", side_effect=clock):
                trial = benchmark.time_one_trial(model, prompt, 100, "cuda")

        self.assertEqual(trial, {"elapsed_sec": 2.25, "prefill_sec": 0.25, "decode_sec": 2.0})
        self.assertEqual(events[:5], [
            ("sync",), ("clock",), ("model", 10, True), ("sync",), ("clock",),
        ])
        self.assertEqual(events[5:-2], [("model", 1, True)] * 99)
        self.assertEqual(events[-2:], [("sync",), ("clock",)])

    def test_rotation_is_balanced_and_decode_rate_counts_99_tokens(self):
        models = {name: object() for name in benchmark.CHECKPOINTS}
        prompt = torch.ones((1, 10), dtype=torch.long)
        events = []

        def warm(model, tokens, num_tokens):
            self.assertIs(tokens, prompt)
            events.append("warm")

        def timed(model, tokens, num_tokens, device):
            self.assertIs(tokens, prompt)
            events.append("timed")
            return {"elapsed_sec": 1.25, "prefill_sec": 0.25, "decode_sec": 1.0}

        with patch.object(benchmark, "run_generation", side_effect=warm):
            with patch.object(benchmark, "time_one_trial", side_effect=timed):
                results, records = benchmark.benchmark_rotating_timing(
                    models, "cpu", prompt, num_rounds=6,
                )

        self.assertEqual(events, ["warm"] * 9 + ["timed"] * 18)
        self.assertEqual(Counter((row["attention"], row["position"]) for row in records), Counter({
            (name, position): 2 for name in models for position in (1, 2, 3)
        }))
        # Every ordering appears once per 6 rounds, so each model follows each other model equally.
        rounds = {}
        for row in records:
            rounds.setdefault(row["round"], []).append((row["position"], row["attention"]))
        orderings = [tuple(name for _, name in sorted(r)) for r in rounds.values()]
        self.assertEqual(sorted(orderings), sorted(itertools.permutations(models)))
        predecessors = Counter(
            (order[i - 1], order[i]) for order in orderings for i in range(1, len(order))
        )
        self.assertEqual(set(predecessors.values()), {2})
        for result in results.values():
            self.assertEqual(len(result["trial_elapsed_sec"]), 6)
            self.assertEqual(result["median_tokens_per_sec"], 80.0)
            self.assertEqual(result["median_decode_tokens_per_sec"], 99.0)
            self.assertAlmostEqual(result["median_decode_ms_per_token"], 1000 / 99)
            self.assertEqual(result["prefill_iqr_sec"], 0)
            self.assertNotIn("peak_memory_mb", result)

        for count in (1, 2, 3, 4, 9):
            with self.subTest(rounds=count), self.assertRaises(ValueError):
                benchmark.benchmark_rotating_timing(models, "cpu", prompt, num_rounds=count)

    def test_memory_pass_is_untimed_and_resets_after_baseline(self):
        events = []
        prompt = torch.ones((1, 10), dtype=torch.long)

        def baseline():
            events.append("baseline")
            return 10_000_000

        def peak():
            events.append("peak")
            return 12_000_000

        with contextlib.ExitStack() as stack:
            generation = stack.enter_context(patch.object(
                benchmark, "run_generation", side_effect=lambda *args: events.append("generation"),
            ))
            stack.enter_context(patch.object(benchmark.time, "perf_counter", side_effect=AssertionError("Memory pass timed a run")))
            stack.enter_context(patch.object(torch.cuda, "synchronize", side_effect=lambda: events.append("sync")))
            stack.enter_context(patch.object(torch.cuda, "memory_allocated", side_effect=baseline))
            stack.enter_context(patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=lambda: events.append("reset")))
            stack.enter_context(patch.object(torch.cuda, "max_memory_allocated", side_effect=peak))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            result = benchmark.benchmark_memory("mha", object(), "cuda", prompt)

        self.assertEqual(generation.call_count, 6)  # Three warm-ups, three measured runs.
        self.assertEqual(events, ["generation"] * 3 + ["sync", "baseline", "reset"] + ["generation"] * 3 + ["sync", "peak"])
        self.assertEqual(result, {"baseline_memory_mb": 10.0, "extra_memory_mb": 2.0, "peak_memory_mb": 12.0})

    def test_json_contains_settings_results_and_raw_trials(self):
        settings = {"device": "cpu", "prompt_seed": 0, "memory_runs": 3}
        results = {"mha": {"median_prefill_sec": 0.25, "peak_memory_mb": None}}
        trials = [{"attention": "mha", "round": 1, "position": 1, "decode_sec": 1.0}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "results.json"
            benchmark.write_results_json(path, settings, results, trials)
            saved = json.loads(path.read_text())
        self.assertEqual(saved["settings"], settings)
        self.assertEqual(saved["results"], results)
        self.assertEqual(saved["trials"], trials)
        self.assertIn("created_at_utc", saved)


if __name__ == "__main__":
    unittest.main()
