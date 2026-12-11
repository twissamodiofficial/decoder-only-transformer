import argparse
import itertools
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
import torch
import wandb

from modules.attention.CausalSelfAttentionWithKvCache import CausalSelfAttentionWithKvCache
from modules.attention.MultiQueryCausalAttention import MultiQueryCausalAttention
from modules.attention.GroupedQueryAttention import GroupedQueryAttention
from modules.attention.rope_embedding import precompute_rope_angles
from modules.transformer.gpt_clone import GPTClone
import modules.config as config


CHECKPOINTS = {
    "mha": (CausalSelfAttentionWithKvCache, f"{config.MHA_CHECKPOINT_DIR}/best.pt"),
    "gqa": (GroupedQueryAttention, f"{config.GQA_CHECKPOINT_DIR}/best.pt"),
    "mqa": (MultiQueryCausalAttention, f"{config.MQA_CHECKPOINT_DIR}/best.pt"),
}
NUM_TOKENS = 100
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
AUTOCAST_DTYPE = torch.bfloat16  # set from --dtype


def load_model(attention_module, checkpoint_path, device, max_positions=config.MAX_SEQ_LEN):
    model = GPTClone(
        config.VOCAB_SIZE,
        config.EMBED_DIM,
        config.NUM_HEADS,
        config.NUM_LAYERS,
        attention_module,
        config.MLP_RATIO,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    # RoPE table isn't checkpointed, so it can grow without retraining
    for module in model.modules():
        if hasattr(module, "rope_angles") and module.rope_angles.size(0) < max_positions:
            module.rope_angles = precompute_rope_angles(max_positions, module.head_dim).to(device)
    model.eval()
    return model


def run_generation(model, input_ids, num_tokens, device=None):
    """Start with an empty cache; supplying a device enables phase timing."""
    if num_tokens < 1:
        raise ValueError("num_tokens must be positive")
    # positions fed to the model: the prompt plus every generated token except the last
    kv_cache = model.allocate_kv_cache(
        input_ids.size(0), input_ids.size(1) + num_tokens - 1, AUTOCAST_DTYPE, input_ids.device,
    )
    # bf16 autocast lets SDPA use FlashAttention, which supports enable_gqa
    autocast = torch.autocast(
        device_type=input_ids.device.type, dtype=AUTOCAST_DTYPE,
        enabled=AUTOCAST_DTYPE != torch.float32,
    )

    with torch.no_grad(), autocast:
        if device is not None:
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()

        # prefill: process the prompt once, building the initial cache
        logits, kv_cache = model(input_ids, kv_cache, last_only=True)
        next_token = logits[:, -1:, :].argmax(dim=-1)

        if device is not None:
            if device == "cuda":
                torch.cuda.synchronize()
            prefill_end = time.perf_counter()

        # decode: one new token at a time, reusing the cache
        for _ in range(num_tokens - 1):
            logits, kv_cache = model(next_token, kv_cache, last_only=True)
            next_token = logits[:, -1:, :].argmax(dim=-1)

        if device is not None:
            if device == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            return {
                "elapsed_sec": end - start,
                "prefill_sec": prefill_end - start,
                "decode_sec": end - prefill_end,
            }


def time_one_trial(model, input_ids, num_tokens, device):
    """Measure prefill and the whole decode loop, synchronizing at phase boundaries."""
    if num_tokens < 2:
        raise ValueError("At least two generated tokens are needed to measure decode")
    return run_generation(model, input_ids, num_tokens, device=device)


def summarize_trials(trials, num_tokens, batch_size=1):
    """Summarize timing; tokens/sec counts every sequence in the batch."""
    trial_elapsed_sec = [trial["elapsed_sec"] for trial in trials]
    trial_tokens_per_sec = [batch_size * num_tokens / elapsed for elapsed in trial_elapsed_sec]
    elapsed_quartiles = statistics.quantiles(trial_elapsed_sec, method="inclusive")
    throughput_quartiles = statistics.quantiles(trial_tokens_per_sec, method="inclusive")
    result = {
        "trial_elapsed_sec": trial_elapsed_sec,
        "median_elapsed_sec": statistics.median(trial_elapsed_sec),
        "elapsed_iqr_sec": elapsed_quartiles[2] - elapsed_quartiles[0],
        "median_tokens_per_sec": statistics.median(trial_tokens_per_sec),
        "tokens_per_sec_iqr": throughput_quartiles[2] - throughput_quartiles[0],
    }
    decode_steps = num_tokens - 1
    phase_metrics = (
        ([trial["prefill_sec"] for trial in trials], "median_prefill_sec", "prefill_iqr_sec"),
        ([trial["decode_sec"] for trial in trials], "median_decode_sec", "decode_iqr_sec"),
        ([1000 * trial["decode_sec"] / decode_steps for trial in trials],
         "median_decode_ms_per_token", "decode_ms_per_token_iqr"),
        ([batch_size * decode_steps / trial["decode_sec"] for trial in trials],
         "median_decode_tokens_per_sec", "decode_tokens_per_sec_iqr"),
    )
    for values, median_key, iqr_key in phase_metrics:
        quartiles = statistics.quantiles(values, method="inclusive")
        result[median_key] = statistics.median(values)
        result[iqr_key] = quartiles[2] - quartiles[0]
    return result


def benchmark_rotating_timing(
    models, device, input_ids, num_tokens=NUM_TOKENS, warmup_runs=3, num_rounds=30
):
    """Warm up, then time models cycling through every ordering (balances position and predecessor)."""
    names = list(models)
    orders = list(itertools.permutations(names))
    if not names or num_rounds < 2 or num_rounds % len(orders) != 0:
        raise ValueError(
            f"num_rounds must be at least 2 and a multiple of {len(orders)} "
            f"(the number of orderings of {len(names)} models)"
        )

    for name in names:
        for _ in range(warmup_runs):
            run_generation(models[name], input_ids, num_tokens)

    if device == "cuda":
        torch.cuda.synchronize()

    batch_size = input_ids.size(0)
    trials = {name: [] for name in names}
    trial_records = []
    for round_index in range(num_rounds):
        order = orders[round_index % len(orders)]
        for position, name in enumerate(order, start=1):
            trial = time_one_trial(models[name], input_ids, num_tokens, device)
            trials[name].append(trial)
            trial_records.append({
                "attention": name, "round": round_index + 1, "position": position,
                **trial,
                "tokens_per_sec": batch_size * num_tokens / trial["elapsed_sec"],
                "decode_ms_per_token": 1000 * trial["decode_sec"] / (num_tokens - 1),
                "decode_tokens_per_sec": batch_size * (num_tokens - 1) / trial["decode_sec"],
            })

    results = {name: summarize_trials(trials[name], num_tokens, batch_size) for name in names}
    return results, trial_records


def benchmark_memory(
    name, model, device, input_ids, num_tokens=NUM_TOKENS, warmup_runs=3, num_runs=3
):
    """Measure one model's memory with a few untimed generation runs."""
    if num_runs < 1:
        raise ValueError("num_runs must be positive")

    for _ in range(warmup_runs):
        run_generation(model, input_ids, num_tokens)

    baseline_mem_mb = None
    if device == "cuda":
        torch.cuda.synchronize()
        # Includes the loaded model, its buffers, and the shared input prompt.
        baseline_mem_mb = torch.cuda.memory_allocated() / 1e6
        # Warm-up allocations must not contribute to the measured peak.
        torch.cuda.reset_peak_memory_stats()

    for _ in range(num_runs):
        run_generation(model, input_ids, num_tokens)

    if device == "cuda":
        torch.cuda.synchronize()

    peak_mem_mb = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None
    extra_mem_mb = peak_mem_mb - baseline_mem_mb if device == "cuda" else None
    # Additional peak allocation includes both the KV cache and temporary tensors.
    result = {
        "baseline_memory_mb": baseline_mem_mb,
        "extra_memory_mb": extra_mem_mb,
        "peak_memory_mb": peak_mem_mb,
    }

    print(
        f"{name}: {num_runs} untimed memory runs"
        + (
            f", memory: baseline {baseline_mem_mb:.1f} MB, "
            f"extra {extra_mem_mb:.1f} MB, peak {peak_mem_mb:.1f} MB"
            if peak_mem_mb is not None else ", GPU memory: N/A"
        )
    )
    return result


def write_results_json(path, settings, results, trials):
    """Save settings and every trial locally, independently of W&B uploads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        json.dump({
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "settings": settings,
            "results": results,
            "trials": trials,
        }, output, indent=2, allow_nan=False)
        output.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark cached token generation.")
    parser.add_argument(
        "--num-trials", type=int, default=30,
        help="Timed rounds, one trial per model per round, cycling through every model "
             "ordering (default: 30; must be a multiple of 6).",
    )
    parser.add_argument(
        "--prompt-len", type=int, default=128,
        help="Tokens in the shared prompt (default: 128).",
    )
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Sequences generated together (default: 1).",
    )
    parser.add_argument(
        "--dtype", choices=DTYPES, default="bf16",
        help="Autocast dtype for generation; weights stay fp32 (default: bf16).",
    )
    parser.add_argument(
        "--output-json", type=Path,
        help="Results file (default: a timestamped file under benchmark_results/).",
    )
    args = parser.parse_args()
    num_orderings = math.factorial(len(CHECKPOINTS))
    if args.num_trials < num_orderings or args.num_trials % num_orderings != 0:
        parser.error(f"--num-trials must be a positive multiple of {num_orderings}")
    if args.prompt_len < 1:
        parser.error("--prompt-len must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running benchmark on {device}\n")

    num_tokens = NUM_TOKENS
    prompt_len = args.prompt_len
    batch_size = args.batch_size
    AUTOCAST_DTYPE = DTYPES[args.dtype]
    # positions fed to the model: the prompt plus all generated tokens except the last
    max_positions = max(config.MAX_SEQ_LEN, prompt_len + num_tokens - 1)
    warmup_runs = 3
    memory_runs = 3
    prompt_seed = 0
    # Generate on CPU with an independent RNG, then share the same tensor across models.
    prompt_generator = torch.Generator().manual_seed(prompt_seed)
    input_ids = torch.randint(
        0, config.VOCAB_SIZE, (batch_size, prompt_len), generator=prompt_generator,
    ).to(device)
    gpu_name = torch.cuda.get_device_name() if device == "cuda" else None
    torch_version = str(torch.__version__)
    print(f"GPU: {gpu_name or 'CPU'}; PyTorch: {torch_version}\n")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_json = args.output_json or (
        Path("benchmark_results") / f"benchmark_prompt{prompt_len}_batch{batch_size}_{timestamp}.json"
    )
    run_config = {
        "num_trials": args.num_trials,
        "num_rounds": args.num_trials,
        "num_tokens": num_tokens,
        "decode_steps": num_tokens - 1,
        "prompt_len": prompt_len,
        "prompt_seed": prompt_seed,
        "batch_size": batch_size,
        "autocast_dtype": args.dtype,
        "max_positions": max_positions,
        "warmup_runs": warmup_runs,
        "memory_runs": memory_runs,
        "device": device,
        "gpu_name": gpu_name,
        "torch_version": torch_version,
        "max_seq_len": config.MAX_SEQ_LEN,
        "timing_clock": "perf_counter",
        "quartile_method": "inclusive",
        "timing_order": "all_permutations",
        "memory_measurement": "separate_single_model_pass",
        "phase_timing": "prefill_through_first_token_then_whole_decode_loop",
        "output_json": str(output_json),
        "checkpoint_paths": {name: path for name, (_, path) in CHECKPOINTS.items()},
    }

    # Keep all models loaded for timing so loading is outside every timed trial.
    models = {
        name: load_model(attention_module, checkpoint_path, device, max_positions)
        for name, (attention_module, checkpoint_path) in CHECKPOINTS.items()
    }
    for name in models:
        model_dtype = str(next(models[name].parameters()).dtype)
        run_config[f"{name}_dtype"] = model_dtype
        print(f"{name} dtype: {model_dtype}")

    try:
        wandb.init(
            project=config.WANDB_PROJECT,
            job_type="inference-benchmark",
            config=run_config,
        )
        wandb_enabled = True
    except Exception as error:
        print(f"W&B initialization failed ({type(error).__name__}); continuing with local JSON results.")
        wandb_enabled = False

    print("\n--- Rotating timing pass ---")
    results, trial_records = benchmark_rotating_timing(
        models, device, input_ids, num_tokens=num_tokens,
        warmup_runs=warmup_runs, num_rounds=args.num_trials,
    )

    # Release every timing model before measuring one model's peak memory.
    models.clear()
    del models
    if device == "cuda":
        torch.cuda.empty_cache()

    print("\n--- Separate memory pass ---")
    for name, (attention_module, checkpoint_path) in CHECKPOINTS.items():
        model = load_model(attention_module, checkpoint_path, device, max_positions)
        memory_result = benchmark_memory(
            f"{name} memory pass", model, device, input_ids=input_ids,
            num_tokens=num_tokens, warmup_runs=warmup_runs, num_runs=memory_runs,
        )
        # Final timing statistics come exclusively from the rotating pass.
        for key in ("baseline_memory_mb", "extra_memory_mb", "peak_memory_mb"):
            results[name][key] = memory_result[key]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    # Save before W&B uploads so local results survive a logging failure.
    write_results_json(output_json, run_config, results, trial_records)
    print(f"\nResults saved to {output_json}")

    print("\n--- Summary ---")
    for name, result in results.items():
        peak_mem = result["peak_memory_mb"]
        mem_str = (
            f"baseline {result['baseline_memory_mb']:.1f} MB, "
            f"extra {result['extra_memory_mb']:.1f} MB, peak {peak_mem:.1f} MB"
            if peak_mem is not None else "N/A"
        )
        print(
            f"{name}: median {result['median_tokens_per_sec']:.1f} tok/s "
            f"(IQR {result['tokens_per_sec_iqr']:.1f} tok/s), "
            f"median {result['median_elapsed_sec']:.3f}s "
            f"(IQR {result['elapsed_iqr_sec']:.3f}s), "
            f"prefill {1000 * result['median_prefill_sec']:.2f} ms "
            f"(IQR {1000 * result['prefill_iqr_sec']:.2f} ms), "
            f"decode {result['median_decode_ms_per_token']:.2f} ms/token "
            f"(IQR {result['decode_ms_per_token_iqr']:.2f} ms/token), "
            f"decode {result['median_decode_tokens_per_sec']:.1f} tok/s "
            f"(IQR {result['decode_tokens_per_sec_iqr']:.1f} tok/s), GPU memory: {mem_str}"
        )

    if wandb_enabled:
        try:
            summary_keys = [key for key in next(iter(results.values())) if key != "trial_elapsed_sec"]
            table = wandb.Table(columns=["attention", "num_trials", *summary_keys])
            trial_columns = [
                "attention", "round", "position", "elapsed_sec", "tokens_per_sec",
                "prefill_sec", "decode_sec", "decode_ms_per_token", "decode_tokens_per_sec",
            ]
            trials_table = wandb.Table(columns=trial_columns)
            for name, result in results.items():
                wandb.log({
                    f"benchmark/{name}/{key}": result[key]
                    for key in summary_keys if result[key] is not None
                })
                table.add_data(name, args.num_trials, *(result[key] for key in summary_keys))
            for record in trial_records:
                trials_table.add_data(*(record[key] for key in trial_columns))
            wandb.log({
                "inference_benchmark_comparison": table,
                "inference_benchmark_trials": trials_table,
            })
            wandb.finish()
        except Exception as error:
            print(f"W&B logging failed ({type(error).__name__}); results remain saved in {output_json}.")
