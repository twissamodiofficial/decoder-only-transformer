# Attention Mechanism Comparison of a decoder-only transformer

A small GPT-style transformer built from scratch (RoPE, KV cache, custom
training loop) to compare three attention variants: Multi-Head Attention
(MHA), Grouped Query Attention (GQA), and Multi-Query Attention (MQA).

Trained on WikiText-103, tokenized with a custom BPE tokenizer (8000 vocab).

## Setup

- ~12-14M parameter model: `embed_dim=384`, `num_heads=6`, `num_layers=6`
- Trained on GPU cluster, single NVIDIA A40
- 20 epochs, AdamW with weight decay (excluding biases/norms), warmup +
  cosine LR schedule, gradient clipping
- GQA swept over `num_kv_heads=3` (2 query heads per KV pair) and
  `num_kv_heads=2` (3 query heads per KV pair); `num_kv_heads=2` was kept
  as the final config sinced its val loss was close to the 3-head version while
  sharing KV across more query heads
- MQA uses a single shared KV pair across all heads

## Results

### Training / Validation (final, epoch 20)

| Attention | Train loss | Val loss |
|---|---|---|
| MHA | ~2.29 | ~2.36 |
| GQA (3 heads) | ~2.31 | ~2.38 |
| GQA (2 heads) | ~2.32 | ~2.39 |
| MQA | ~2.33 | ~2.40 |

### Test set (held-out, unbiased)

Final checkpoint (best val loss) per attention type, evaluated on the
held-out test set. GQA is the `num_kv_heads=2` config.

| Attention | Test loss |
|---|---|
| MHA | 2.376 |
| GQA (2 heads) | 2.394 |
| MQA | 2.403 |

### Inference benchmark (100 tokens, batch size 1, A40)

![Inference speed and memory comparison](./docs/images/perf_comparison.png)

GQA is the `num_kv_heads=2` config.

| Attention | Tokens/sec | Peak memory (MB) |
|---|---|---|
| MHA | 137.442 | 69.575 |
| GQA (2 heads) | 194.012 | 63.167 |
| MQA | 202.249 | 60.989 |

These are historical single-trial measurements with a 10-token prompt. They have
not yet been rerun using the protocol below. The original report does not preserve
the PyTorch version or measured model dtype.

### Current inference benchmark protocol

The script creates one random token-ID prompt with a dedicated CPU generator
seeded with `0`, then passes the same tensor to all three models. Each model gets
three untimed warm-up runs before any timing starts. All three models stay loaded
for 30 rotating rounds by default, with one timed trial per model per round:
MHA/GQA/MQA, then GQA/MQA/MHA, then MQA/MHA/GQA. Each model occupies each position
10 times. `--num-trials` must be a positive multiple of 3 to keep this balanced.
Every run starts with an empty KV cache. Timing uses `time.perf_counter()` with
CUDA synchronization before prefill, at the prefill/decode boundary, and after
the whole decode loop. Prefill includes processing the prompt and selecting the
first generated token. Decode covers the remaining 99 token predictions, with
no synchronization between individual decode steps. Reported metrics include
combined elapsed time and tokens/sec, prefill time, decode time, decode ms/token,
and decode tokens/sec, with median and interquartile range (IQR) summaries.
Combined timing includes the phase-boundary synchronization.

Settings, environment, summaries, and every trial's round, position, and phase
timings are saved to a timestamped JSON file under `benchmark_results/`, as well
as W&B. Set `--output-json path/to/results.json` for a specific destination. Local
JSON is written before W&B uploads; a W&B initialization or logging failure does
not discard the local benchmark results.

The default is batch size 1, a 128-token prompt, and 100 generated tokens. Compare
prompt lengths explicitly; runtime measurements with random inputs do not establish
longer-context prediction quality:

```bash
python -m modules.inference.benchmark_inference --prompt-len 10 --num-trials 30
python -m modules.inference.benchmark_inference --prompt-len 128 --num-trials 30
python -m modules.inference.benchmark_inference --prompt-len 256 --num-trials 30
```

The prompt and the 99 generated tokens processed during decoding must fit within
the current 512-position limit. The final generated token is not fed back into the
model, so the maximum accepted prompt length is 413.

Record the environment alongside any new results. The script prints these values
and saves them in the W&B run config:

| Environment field | W&B config entry |
|---|---|
| GPU name from the current CUDA device; `null` on CPU | `gpu_name` |
| Actual PyTorch version | `torch_version` |
| Actual loaded parameter dtype for each model | `mha_dtype`, `gqa_dtype`, `mqa_dtype` |

When publishing the rerun, include those actual values with its results table.
Inference currently constructs models in FP32; BF16 autocast in the training loop
is a separate setting.

After timing, all three models are released. A separate pass reloads one model
at a time, warms it up, records baseline allocated memory, resets the peak-memory
counter, and runs the same generation workload three times without timing. This
pass supplies three memory metrics to the printed summary and W&B: baseline, extra (peak minus
baseline), and total peak, in decimal MB. Baseline includes the current model's
weights, buffers, and input prompt. Extra includes KV-cache and temporary tensor
allocations; it is not a cache-only measurement. Timing statistics come from the
rotating pass. GPU memory metrics are unavailable on CPU. Larger batches are a
remaining benchmark step.

Full training curves and test-set evaluation plots: [docs/results.md](./docs/results.md)

## Takeaway

MHA gives the best loss but is the slowest to generate from. MQA is the
fastest and lightest but has the worst loss. GQA lands close to MQA on
speed while staying close to MHA on quality matches why GQA is the
common choice in real models (Llama 2/3, Mistral) rather than either
extreme. Within GQA, dropping from 3 to 2 KV heads cost almost nothing
in loss while closing more of the speed/memory gap to MQA, which is why
it's the config kept here.

## What this project covered

- RoPE positional embeddings, implemented and verified from the formulas
- KV caching for autoregressive decoding, with correct position offsets
- MHA, GQA, and MQA attention, all sharing the same RoPE/cache logic
- Training loop: checkpointing, LR warmup + cosine decay, weight decay
  split (no decay on biases/norms), gradient clipping
- Proper weight initialization for deep residual networks (GPT-2 style)
  — fixed an issue where the model started at a much higher loss than
  expected due to default PyTorch init not accounting for residual depth
- wandb logging for tracking and comparing runs
- Running everything as SLURM batch jobs on a shared GPU cluster
