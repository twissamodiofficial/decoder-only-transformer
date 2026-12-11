# Inference benchmark results

- `bf16_a40/`: final sweep (A40, PyTorch 2.6, BF16 autocast, SDPA). Context 128–4096 x batch 1–64, plus 4096 x 128/256.
- `archive/fp32_a40_math_fallback/`: same sweep in FP32. Not a fair comparison: GQA/MQA fell back to SDPA's math kernel (no FP32 GQA kernel in PyTorch 2.6).

Each JSON holds the run settings, per-model summaries and every timed trial.
