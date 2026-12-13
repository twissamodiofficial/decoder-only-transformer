# Results

MHA vs GQA vs MQA on a small GPT-style decoder trained from scratch on WikiText-103.
Raw data: [`results/evaluation/test_loss.json`](../results/evaluation/test_loss.json) and
[`results/inference/a40_bf16/`](../results/inference/a40_bf16/) (one JSON per sweep config).
Plots are made by `python scripts/plot_results.py`.

## Setup

| | |
|---|---|
| Model | 6 layers, `embed_dim` 384, 6 query heads (`head_dim` 64), MLP ratio 4, RoPE, tied embeddings |
| Variants | MHA: 6 KV heads · GQA-3: 3 · GQA-2: 2 · MQA: 1 |
| Data | WikiText-103 (raw), 16,384-token cased BPE; `@-@` / `@,@` / `@.@` restored. 135.9M train tokens |
| Training | 20 epochs, 1024-token context, batch 16 (16,384 tokens/step), AdamW, warmup + cosine LR, BF16 autocast, seed 42 |
| Hardware | 1× NVIDIA A40 (48 GB), PyTorch 2.6 |

## 1. Quality: test loss

Best checkpoint (lowest validation loss) per variant, held-out test set. One run per variant.

![Test loss vs KV heads](./images/quality_vs_kv_heads.png)

| Variant | KV heads | Params | Test loss | Δ vs MHA | Perplexity | Δ vs MHA |
|---|---|---|---|---|---|---|
| MHA | 6 | 16.94M | 2.8977 | — | 18.13 | — |
| GQA-3 | 3 | 16.05M | 2.9109 | +0.0132 | 18.37 | +1.3% |
| GQA-2 | 2 | 15.76M | 2.9218 | +0.0241 | 18.57 | +2.4% |
| MQA | 1 | 15.46M | 2.9285 | +0.0308 | 18.70 | +3.1% |

Loss rises steadily as KV heads are removed. GQA-3 recovers 57% of the MQA–MHA gap; GQA-2 only 22%.

## 2. Inference speed and memory

**Protocol.** Random prompt shared by all variants, 100 generated tokens (greedy), BF16 autocast,
fused SDPA (FlashAttention, `enable_gqa`), preallocated KV cache, last-position logits only.
3 warm-up runs per model, then 24 timed rounds cycling through all 24 model orderings.
Medians reported; the interquartile range is ≤0.53% of the median in every config.
Memory is measured in a separate single-model pass.

![Decode time vs load](./images/decode_vs_load.png)

### Decode time per step (ms; lower is better)

| Context | Batch | Tokens in flight | MHA | GQA-3 | GQA-2 | MQA | GQA-3 vs MHA | GQA-2 vs MHA | MQA vs MHA |
|---|---|---|---|---|---|---|---|---|---|
| 128 | 1 | 128 | 5.42 | 5.45 | 5.46 | 5.49 | 0.99× | 0.99× | 0.99× |
| 128 | 8 | 1,024 | 5.64 | 5.64 | 5.64 | 5.72 | 1.00× | 1.00× | 0.99× |
| 128 | 32 | 4,096 | 5.67 | 5.69 | 5.67 | 5.68 | 1.00× | 1.00× | 1.00× |
| 128 | 64 | 8,192 | 5.59 | 5.64 | 5.61 | 5.62 | 0.99× | 1.00× | 1.00× |
| 128 | 128 | 16,384 | 5.55 | 5.60 | 5.58 | 5.65 | 0.99× | 1.00× | 0.98× |
| 128 | 256 | 32,768 | 5.59 | 5.60 | 5.60 | 5.65 | 1.00× | 1.00× | 0.99× |
| 512 | 1 | 512 | 5.52 | 5.55 | 5.56 | 5.59 | 1.00× | 0.99× | 0.99× |
| 512 | 8 | 4,096 | 5.71 | 5.70 | 5.69 | 5.77 | 1.00× | 1.00× | 0.99× |
| 512 | 32 | 16,384 | 5.65 | 5.71 | 5.70 | 5.68 | 0.99× | 0.99× | 0.99× |
| 512 | 64 | 32,768 | 5.60 | 5.66 | 5.62 | 5.70 | 0.99× | 1.00× | 0.98× |
| 512 | 128 | 65,536 | 5.57 | 5.61 | 5.59 | 5.66 | 0.99× | 1.00× | 0.98× |
| 512 | 256 | 131,072 | 5.57 | 5.61 | 5.59 | 5.66 | 0.99× | 1.00× | 0.99× |
| 1024 | 1 | 1,024 | 5.50 | 5.55 | 5.53 | 5.59 | 0.99× | 0.99× | 0.98× |
| 1024 | 8 | 8,192 | 5.72 | 5.73 | 5.71 | 5.77 | 1.00× | 1.00× | 0.99× |
| 1024 | 32 | 32,768 | 5.72 | 5.78 | 5.75 | 5.76 | 0.99× | 0.99× | 0.99× |
| 1024 | 64 | 65,536 | 5.66 | 5.69 | 5.69 | 5.72 | 1.00× | 1.00× | 0.99× |
| 1024 | 128 | 131,072 | 5.65 | 5.67 | 5.61 | 5.72 | 1.00× | 1.01× | 0.99× |
| 1024 | 256 | 262,144 | 5.76 | 5.65 | 5.59 | 5.70 | 1.02× | 1.03× | 1.01× |
| 2048 | 1 | 2,048 | 5.54 | 5.57 | 5.56 | 5.60 | 0.99× | 1.00× | 0.99× |
| 2048 | 8 | 16,384 | 5.68 | 5.71 | 5.71 | 5.75 | 0.99× | 0.99× | 0.99× |
| 2048 | 32 | 65,536 | 5.68 | 5.73 | 5.71 | 5.73 | 0.99× | 0.99× | 0.99× |
| 2048 | 64 | 131,072 | 5.69 | 5.67 | 5.69 | 5.74 | 1.00× | 1.00× | 0.99× |
| 2048 | 128 | 262,144 | 5.63 | 5.63 | 5.59 | 5.71 | 1.00× | 1.01× | 0.99× |
| 2048 | 256 | 524,288 | **10.15** | **5.60** | **5.59** | **5.66** | **1.81×** | **1.82×** | **1.79×** |
| 4096 | 1 | 4,096 | 5.54 | 5.56 | 5.55 | 5.59 | 1.00× | 1.00× | 0.99× |
| 4096 | 8 | 32,768 | 5.71 | 5.71 | 5.71 | 5.75 | 1.00× | 1.00× | 0.99× |
| 4096 | 32 | 131,072 | 5.66 | 5.74 | 5.70 | 5.74 | 0.99× | 0.99× | 0.99× |
| 4096 | 64 | 262,144 | 5.79 | 5.71 | 5.67 | 5.72 | 1.01× | 1.02× | 1.01× |
| 4096 | 128 | 524,288 | **9.80** | **5.83** | **5.64** | **5.76** | **1.68×** | **1.74×** | **1.70×** |
| 4096 | 256 | 1,048,576 | **18.82** | **9.91** | **7.28** | **5.72** | **1.90×** | **2.58×** | **3.29×** |

Contexts above 1024 exceed the training length: timing and memory are valid there, predictions are not.

### Memory, prompt processing and throughput (selected configs)

| Context × batch | Extra memory MHA / GQA-3 / GQA-2 / MQA (GB) | Prefill (ms) | Decode throughput (tok/s) |
|---|---|---|---|
| 4096 × 1 | 0.1 / 0.1 / 0.1 / 0.1 | 8 / 7 / 7 / 7 | 181 / 180 / 180 / 179 |
| 4096 × 64 | 5.9 / 4.5 / 4.0 / 3.5 | 366 / 317 / 301 / 284 | 11,052 / 11,207 / 11,282 / 11,194 |
| 2048 × 256 | 11.9 / 9.0 / 8.0 / 7.0 | 689 / 590 / 558 / 526 | 25,211 / 45,729 / 45,807 / 45,221 |
| 4096 × 128 | 11.8 / 8.9 / 8.0 / 7.0 | 733 / 634 / 603 / 570 | 13,063 / 21,964 / 22,697 / 22,229 |
| 4096 × 256 | 23.6 / 17.9 / 15.9 / 14.0 | 1460 / 1265 / 1200 / 1136 | 13,603 / 25,822 / 35,149 / 44,782 |

All columns are in the order MHA / GQA-3 / GQA-2 / MQA. "Extra memory" is peak minus weights during
generation: KV cache plus prompt-processing activations. The KV cache alone at 4096 × 256 is
9.7 / 4.8 / 3.2 / 1.6 GB (BF16).

## 3. Analysis

**When KV sharing pays off.** Every decode step costs a fixed ~5.7 ms here (launching ~100 small
GPU operations from Python) plus the time to read the KV cache. While the cache read is shorter
than that overhead, all variants run at the same speed. A rough estimate of where each variant
starts to slow is the load at which its cache read alone would take as long as the overhead:

```
tokens in flight ≈ overhead × memory bandwidth / KV bytes per token
                 ≈ 5.7 ms × 696 GB/s / KV bytes per token
```

| Variant | KV bytes per token (BF16) | Predicted turning point | Observed |
|---|---|---|---|
| MHA | 9,216 | ~430k | flat at 262k, slower at 524k (consistent) |
| GQA-3 | 4,608 | ~860k | barely above the floor at 524k, 9.9 ms at 1.05M (consistent) |
| GQA-2 | 3,072 | ~1.3M | already 7.3 ms at 1.05M (slows earlier than estimated) |
| MQA | 1,536 | ~2.6M | flat at 1.05M (estimate is beyond the tested range) |

This estimates where slowing starts, not the step time: the cache read partly overlaps the fixed
overhead, so measured times fall between "read only" and "overhead + read" (MHA at 524k: 6.9 and
12.6 ms estimated, ~10 ms measured). The ordering of the variants matches the estimate.

**Trade-off.** At 1M tokens in flight:

| Variant | Perplexity cost | KV cache | Decode speedup | Prefill speedup |
|---|---|---|---|---|
| GQA-3 | +1.3% | ½ | 1.90× | 1.15× |
| GQA-2 | +2.4% | ⅓ | 2.58× | 1.22× |
| MQA | +3.1% | ⅙ | 3.29× | 1.28× |

Below ~0.5M tokens in flight none of them is faster than MHA, so the quality cost buys nothing there.

**Reproducibility.** MHA, GQA-2 and MQA were benchmarked in two separate sweeps (3-model and 4-model);
their decode times agree within ~1% (e.g. MHA 18.73 vs 18.82 ms, GQA-2 7.29 vs 7.28 ms at 1M).

## 4. Limitations

- **One run per variant.** The gaps to MHA are likely real; the smaller gaps between neighbours (GQA-2 vs MQA: 0.007) may be partly seed noise.
- **Parameter count changes with KV heads.** Removing KV heads also removes their weights (MQA has ~9% fewer parameters than MHA), so the quality cost includes both effects, as it would in practice.
- **High per-step overhead.** ~5.7 ms of Python/launch overhead pushes the turning points far out. Production-style decoding (CUDA graphs, fused kernels) should move them about 5× earlier.
- **GQA and MQA never reached their full speedups** (2× / 3× / 6×): that needs more than ~2.6M tokens in flight, where MHA runs out of memory.
- **Custom tokenizer.** Losses are not comparable to published WikiText-103 numbers or to this project's earlier 8k-vocab runs.

## 5. Follow-ups (not done)

- **Equal-size variants:** widen GQA/MQA's MLP to match MHA's parameter count, to separate the cost of sharing K/V from the cost of a smaller model.
- **More seeds:** 2–3 runs per variant for error bars on the quality gaps.
- **Lower decode overhead:** CUDA graphs (`torch.compile(mode="reduce-overhead")`), to check whether the turning points move earlier as the estimate suggests.
- **Larger loads:** past ~2.6M tokens in flight, to see GQA/MQA approach their full speedups.
- **More data:** a larger corpus (e.g. FineWeb-Edu) instead of repeating WikiText-103 for 20 epochs.

## Earlier results (superseded)

An earlier version (8k lowercase vocab, 256-token context, hand-written attention, `torch.cat`
KV cache, FP32 batch-1 benchmark) reported MHA as the slowest variant at batch 1. That was a
benchmarking artifact (no warm-up), and those numbers are not comparable to the ones above.
They remain in git history.
