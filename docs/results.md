# Results

MHA vs GQA vs MQA on a small GPT-style decoder trained from scratch on WikiText-103.
Raw data: [`results/evaluation/test_loss.json`](../results/evaluation/test_loss.json) and
[`results/inference/a40_bf16/`](../results/inference/a40_bf16/) (one JSON per sweep config).

## Setup

| | |
|---|---|
| Model | 6 layers, `embed_dim` 384, 6 query heads (`head_dim` 64), MLP ratio 4, RoPE, tied embeddings |
| Variants | MHA: 6 KV heads · GQA: 2 KV heads · MQA: 1 KV head |
| Data | WikiText-103 (raw), 16,384-token cased BPE; `@-@` / `@,@` / `@.@` restored. 135.9M train tokens |
| Training | 20 epochs, 1024-token context, batch 16 (16,384 tokens/step), AdamW, warmup + cosine LR, BF16 autocast, seed 42 |
| Hardware | 1× NVIDIA A40 (48 GB), PyTorch 2.6 |

## 1. Quality: test loss

Best checkpoint (lowest validation loss) per variant, held-out test set. One run per variant.

| Variant | KV heads | Params | Test loss | Δ vs MHA | Perplexity | Δ vs MHA |
|---|---|---|---|---|---|---|
| MHA | 6 | 16.94M | 2.8977 | — | 18.13 | — |
| GQA | 2 | 15.76M | 2.9218 | +0.0241 | 18.57 | +2.4% |
| MQA | 1 | 15.46M | 2.9285 | +0.0308 | 18.70 | +3.1% |

## 2. Inference speed and memory

**Protocol.** Random prompt shared by all variants, 100 generated tokens (greedy), BF16 autocast,
fused SDPA (FlashAttention, `enable_gqa`), preallocated KV cache, last-position logits only.
3 warm-up runs per model, then 12 timed rounds cycling through all 6 model orderings.
Medians reported; the interquartile range is ≤0.41% of the median in every config.
Memory is measured in a separate single-model pass.

### Decode time per step (ms; lower is better)

| Context | Batch | Tokens in flight | MHA | GQA | MQA | GQA vs MHA | MQA vs MHA |
|---|---|---|---|---|---|---|---|
| 128 | 1 | 128 | 5.50 | 5.53 | 5.58 | 1.00× | 0.99× |
| 128 | 8 | 1,024 | 5.68 | 5.70 | 5.75 | 1.00× | 0.99× |
| 128 | 32 | 4,096 | 5.69 | 5.71 | 5.72 | 1.00× | 1.00× |
| 128 | 64 | 8,192 | 5.65 | 5.65 | 5.69 | 1.00× | 0.99× |
| 128 | 128 | 16,384 | 5.61 | 5.63 | 5.67 | 1.00× | 0.99× |
| 128 | 256 | 32,768 | 5.61 | 5.64 | 5.68 | 1.00× | 0.99× |
| 512 | 1 | 512 | 5.56 | 5.59 | 5.62 | 0.99× | 0.99× |
| 512 | 8 | 4,096 | 5.73 | 5.72 | 5.79 | 1.00× | 0.99× |
| 512 | 32 | 16,384 | 5.71 | 5.75 | 5.74 | 0.99× | 1.00× |
| 512 | 64 | 32,768 | 5.68 | 5.68 | 5.77 | 1.00× | 0.99× |
| 512 | 128 | 65,536 | 5.64 | 5.67 | 5.72 | 0.99× | 0.99× |
| 512 | 256 | 131,072 | 5.68 | 5.67 | 5.72 | 1.00× | 0.99× |
| 1024 | 1 | 1,024 | 5.57 | 5.60 | 5.65 | 0.99× | 0.99× |
| 1024 | 8 | 8,192 | 5.77 | 5.78 | 5.83 | 1.00× | 0.99× |
| 1024 | 32 | 32,768 | 5.74 | 5.80 | 5.79 | 0.99× | 0.99× |
| 1024 | 64 | 65,536 | 5.74 | 5.79 | 5.78 | 0.99× | 0.99× |
| 1024 | 128 | 131,072 | 5.66 | 5.66 | 5.78 | 1.00× | 0.98× |
| 1024 | 256 | 262,144 | 5.77 | 5.64 | 5.73 | 1.02× | 1.01× |
| 2048 | 1 | 2,048 | 5.57 | 5.60 | 5.63 | 1.00× | 0.99× |
| 2048 | 8 | 16,384 | 5.76 | 5.76 | 5.81 | 1.00× | 0.99× |
| 2048 | 32 | 65,536 | 5.75 | 5.77 | 5.80 | 1.00× | 0.99× |
| 2048 | 64 | 131,072 | 5.72 | 5.73 | 5.77 | 1.00× | 0.99× |
| 2048 | 128 | 262,144 | 5.69 | 5.66 | 5.79 | 1.01× | 0.98× |
| 2048 | 256 | 524,288 | **10.19** | 5.71 | 5.78 | **1.78×** | **1.76×** |
| 4096 | 1 | 4,096 | 5.55 | 5.59 | 5.64 | 0.99× | 0.99× |
| 4096 | 8 | 32,768 | 5.75 | 5.74 | 5.80 | 1.00× | 0.99× |
| 4096 | 32 | 131,072 | 5.69 | 5.75 | 5.79 | 0.99× | 0.98× |
| 4096 | 64 | 262,144 | 5.80 | 5.76 | 5.80 | 1.01× | 1.00× |
| 4096 | 128 | 524,288 | **9.75** | 5.72 | 5.83 | **1.70×** | **1.67×** |
| 4096 | 256 | 1,048,576 | **18.73** | **7.29** | 5.75 | **2.57×** | **3.26×** |

Contexts above 1024 exceed the training length: timing and memory are valid there, predictions are not.

### Memory, prompt processing and throughput (selected configs)

| Context × batch | Extra memory MHA / GQA / MQA (GB) | Prefill MHA / GQA / MQA (ms) | Decode throughput MHA / GQA / MQA (tok/s) |
|---|---|---|---|
| 4096 × 1 | 0.1 / 0.1 / 0.1 | 8 / 7 / 7 | 180 / 179 / 177 |
| 4096 × 64 | 5.9 / 4.0 / 3.5 | 367 / 302 / 286 | 11,033 / 11,103 / 11,038 |
| 2048 × 256 | 11.9 / 8.0 / 7.0 | 691 / 560 / 528 | 25,123 / 44,818 / 44,256 |
| 4096 × 128 | 11.8 / 8.0 / 7.0 | 734 / 603 / 570 | 13,126 / 22,380 / 21,970 |
| 4096 × 256 | 23.6 / 15.9 / 14.0 | 1463 / 1203 / 1139 | 13,666 / 35,140 / 44,491 |

"Extra memory" is peak minus weights, during generation: KV cache plus prompt-processing activations.
The KV cache alone at 4096 × 256 is 9.7 / 3.2 / 1.6 GB (BF16).

## 3. Analysis

**When KV sharing pays off.** Every decode step costs a fixed ~5.7 ms here (launching ~100 small
GPU operations from Python) plus the time to read the KV cache. While the cache read is shorter
than that overhead, all three variants run at the same speed. Each variant slows down once its
cache read takes longer, so the turning point is roughly

```
tokens in flight ≈ overhead × memory bandwidth / KV bytes per token
                 ≈ 5.7 ms × 696 GB/s / KV bytes per token
```

| Variant | KV bytes per token (BF16) | Predicted turning point | Observed |
|---|---|---|---|
| MHA | 9,216 | ~430k | flat at 262k, slower at 524k |
| GQA | 3,072 | ~1.3M | just starting to slow at 1.05M |
| MQA | 1,536 | ~2.6M | still flat at 1.05M |

Past its turning point MHA reads its cache at about the A40's peak bandwidth (~9.7 GB in ~13 ms above the floor).

**Trade-off.** In a single run, GQA costs +2.4% perplexity and MQA +3.1%. In return they give
no speedup below ~0.5M tokens in flight, and 2.57× / 3.26× faster decoding, 1.22× / 1.28× faster
prompt processing and a 3× / 6× smaller KV cache at 1M tokens in flight.

## 4. Limitations and open questions

- **One run per variant.** The gaps to MHA (+0.024, +0.031) are likely real; the 0.007 GQA–MQA gap may be seed noise. Needs 2–3 seeds.
- **Parameter count is confounded.** Fewer KV heads also means fewer parameters (MHA has ~9% more), so the quality gap mixes K/V sharing with model size. Needs iso-parameter variants.
- **High per-step overhead.** ~5.7 ms of Python/launch overhead pushes the turning points far out. Production-style decoding (CUDA graphs, fused kernels) should move them about 5× earlier.
- **GQA and MQA never reached their full 3× / 6× speedups**: that needs more than ~2.6M tokens in flight, where MHA runs out of memory.
- **Custom tokenizer.** Losses are not comparable to published WikiText-103 numbers or to this project's earlier 8k-vocab runs.

## 5. Follow-ups (not done)

- **Equal-size variants:** widen GQA/MQA's MLP to match MHA's parameter count, to separate the cost of sharing K/V from the cost of a smaller model.
- **More seeds:** 2–3 runs per variant for error bars on the quality gaps.
- **Lower decode overhead:** CUDA graphs (`torch.compile(mode="reduce-overhead")`), to check that the turning points move earlier as the formula predicts.
- **Larger loads:** past ~2.6M tokens in flight, to see GQA/MQA approach their full 3× / 6× speedups.
- **More data:** a larger corpus (e.g. FineWeb-Edu) instead of repeating WikiText-103 for 20 epochs.

## Earlier results (superseded)

An earlier version (8k lowercase vocab, 256-token context, hand-written attention, `torch.cat`
KV cache, FP32 batch-1 benchmark) reported MHA as the slowest variant at batch 1. That was a
benchmarking artifact (no warm-up), and those numbers are not comparable to the ones above.
They remain in git history.
