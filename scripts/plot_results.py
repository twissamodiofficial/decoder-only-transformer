"""Make the README plots from results/: decode time vs load, and test loss vs KV heads."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEP_DIR = Path("results/inference/a40_bf16")
TEST_LOSS = Path("results/evaluation/test_loss.json")
OUT_DIR = Path("docs/images")
CONTEXT = 4096  # the decode plot sweeps batch size at this context

# fixed colour per variant, same in every plot
VARIANTS = {
    "mha": ("MHA (6 KV heads)", "#257de0"),
    "gqa3": ("GQA-3 (3 KV heads)", "#f47230"),
    "gqa": ("GQA-2 (2 KV heads)", "#00b894"),
    "mqa": ("MQA (1 KV head)", "#f2a600"),
}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def plot_decode():
    points = {name: [] for name in VARIANTS}
    for path in SWEEP_DIR.glob("*.json"):
        data = json.loads(path.read_text())
        s = data["settings"]
        if s["prompt_len"] != CONTEXT:
            continue
        for name in VARIANTS:
            points[name].append((s["prompt_len"] * s["batch_size"], data["results"][name]["median_decode_ms_per_token"]))

    fig, ax = plt.subplots(figsize=(8, 5))
    style(ax)
    for name, (label, color) in VARIANTS.items():
        xs, ys = zip(*sorted(points[name]))
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, label=label)
        ax.annotate(f"{label.split(' ')[0]}  {ys[-1]:.1f} ms", (xs[-1], ys[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [f"{x // 1024}k" if x < 1 << 20 else "1M" for x in xs])
    ax.set_xlim(right=xs[-1] * 2.6)  # room for the end labels
    ax.set_ylim(0, None)
    ax.set_xlabel(f"Tokens in flight (batch × context, context = {CONTEXT})", color=TEXT)
    ax.set_ylabel("Decode time per step (ms)", color=TEXT)
    ax.set_title("Decode time vs load: flat until the KV cache read outgrows the fixed overhead",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "decode_vs_load.png", dpi=160)


def plot_quality():
    results = json.loads(TEST_LOSS.read_text())["results"]
    order = sorted(VARIANTS, key=lambda n: results[n]["num_kv_heads"])
    xs = [results[n]["num_kv_heads"] for n in order]
    ys = [results[n]["test_loss"] for n in order]

    fig, ax = plt.subplots(figsize=(8, 5))
    style(ax)
    ax.plot(xs, ys, color=MUTED, linewidth=1.5, zorder=1)
    for n, (label, color) in VARIANTS.items():  # legend in the same order as the decode plot
        x, y = results[n]["num_kv_heads"], results[n]["test_loss"]
        ax.scatter([x], [y], s=70, color=color, edgecolor="white", linewidth=2, zorder=2, label=label)
        ax.annotate(f"{label.split(' ')[0]}  {y:.3f}", (x, y), xytext=(8, 6),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xticks(xs)
    ax.set_xlim(0.5, 6.9)
    ax.set_xlabel("KV heads (out of 6 query heads)", color=TEXT)
    ax.set_ylabel("Test loss (lower is better)", color=TEXT)
    ax.set_title("Test loss vs KV heads: each removed KV head costs a little quality",
                 loc="left", fontsize=11, color=TEXT)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "quality_vs_kv_heads.png", dpi=160)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_decode()
    plot_quality()
    print(f"Saved plots to {OUT_DIR}/")
