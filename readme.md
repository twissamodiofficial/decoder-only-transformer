# KV-sharing attention: MHA vs GQA vs MQA

A small GPT-style decoder built from scratch (RoPE, preallocated KV cache, fused SDPA attention,
custom training loop) to measure what sharing key/value heads costs in quality and buys in
inference speed and memory: Multi-Head (MHA, 6 KV heads), Grouped-Query (GQA-3 and GQA-2) and
Multi-Query Attention (MQA, 1).

Full results, protocol and limitations: [docs/results.md](./docs/results.md).

## Key results

~16M-parameter models, 20 epochs on WikiText-103 (16k cased BPE, 1024-token context), one A40.

| Variant | KV heads | Test loss | Perplexity vs MHA | KV cache | Decode speed vs MHA at 1M tokens in flight |
|---|---|---|---|---|---|
| MHA | 6 | 2.8977 | — | 1× | 1× |
| GQA-3 | 3 | 2.9109 | +1.3% | ½ | 1.90× |
| GQA-2 | 2 | 2.9218 | +2.4% | ⅓ | 2.58× |
| MQA | 1 | 2.9285 | +3.1% | ⅙ | 3.29× |

![Decode time vs load](./docs/images/decode_vs_load.png)

- Below ~0.5M tokens in flight (batch × context) all variants decode at the same speed: each step is
  dominated by a fixed ~5.7 ms of launch overhead, not by reading the KV cache.
- Each variant slows down once its cache read exceeds that overhead, at roughly
  `overhead × memory bandwidth / KV bytes per token` tokens in flight
  (~430k for MHA, ~860k for GQA-3, ~1.3M for GQA-2, ~2.6M for MQA), which matches the measurements.

![Test loss vs KV heads](./docs/images/quality_vs_kv_heads.png)

- Each removed KV head costs a little quality; GQA-3 sits about halfway between MHA and MQA.
- Quality numbers come from one run per variant, and fewer KV heads also means fewer parameters;
  see the limitations and follow-ups in [docs/results.md](./docs/results.md).

## Running it

SLURM scripts are submitted from the repo root.

```bash
python -m modules.data.data_loader.prepare_data      # tokenizer + tokenized splits (once)

ATTENTION=mha sbatch scripts/slurm/train.sh          # also gqa, gqa3, mqa
ATTENTION=mha RESUME=1 sbatch scripts/slurm/train.sh # continue a run that hit the time limit

sbatch scripts/slurm/evaluate.sh                     # test loss for every variant
sbatch scripts/slurm/infer_sweep.sh                  # context x batch decode benchmark (one W&B run)
python scripts/plot_results.py                       # plots in docs/images/ (needs matplotlib)

python -m unittest discover -s tests                 # correctness tests (CPU)
```

Settings live in `modules/config.py`; results are written to `benchmark_results/` (benchmark)
and logged to the `kv-sharing-attention` W&B project.

## Layout

```
modules/variants.py   the attention variants and their checkpoint folders
modules/attention/    MHA, GQA, MQA, shared SDPA helper, KV cache, RoPE
modules/transformer/  GPT model (embedding, blocks, tied output head)
modules/training/     training loop (resumable), evaluation
modules/inference/    decode benchmark
modules/data/         tokenizer training and tokenization
scripts/slurm/        cluster jobs
scripts/plot_results.py  README plots
results/              evaluation and benchmark results (JSON)
docs/results.md       write-up
tests/                attention, cache, benchmark and resume tests
```

## What this project covers

- RoPE, implemented from the formulas
- MHA, GQA and MQA on fused `scaled_dot_product_attention` (`enable_gqa`, no K/V copies)
- Preallocated KV cache written in place, with correct position offsets for chunked prefill
- Training loop: AdamW with decay split, warmup + cosine LR, gradient clipping, BF16 autocast,
  GPT-2-style residual init, exact resume (optimizer, scheduler, RNG, W&B run)
- A decode benchmark with warm-up, balanced model ordering, phase timing, separate memory pass,
  and a context × batch sweep
- Tests checking cached vs full-sequence outputs, causal masking, and resume equivalence
