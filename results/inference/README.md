# Inference benchmark results

- `a40_bf16/`: MHA, GQA-3, GQA-2 and MQA; context 128–4096 x batch 1–256 sweep, 24 trials (A40, PyTorch 2.6, BF16 autocast, SDPA,
  preallocated KV cache, last-position logits). Checkpoints: 16k cased tokenizer, 1024-token training.

Each JSON holds the run settings, per-model summaries and every timed trial.
