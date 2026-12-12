"""Upload a folder of sweep JSONs to W&B as one run: a table plus decode-time charts."""

import argparse
import json
from pathlib import Path

import wandb

import modules.config as config


def load_rows(folder):
    """One row per (config, variant), sorted by context, batch, variant."""
    rows = []
    for path in Path(folder).glob("*.json"):
        data = json.loads(path.read_text())
        settings = data["settings"]
        for name, r in data["results"].items():
            rows.append({
                "context": settings["prompt_len"],
                "batch": settings["batch_size"],
                "tokens_in_flight": settings["prompt_len"] * settings["batch_size"],
                "variant": name,
                "decode_ms_per_step": r["median_decode_ms_per_token"],
                "decode_tokens_per_sec": r["median_decode_tokens_per_sec"],
                "prefill_ms": 1000 * r["median_prefill_sec"],
                "extra_memory_mb": r["extra_memory_mb"],
            })
    return sorted(rows, key=lambda row: (row["context"], row["batch"], row["variant"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Folder of benchmark JSONs from one sweep.")
    args = parser.parse_args()

    rows = load_rows(args.folder)
    if not rows:
        raise SystemExit(f"No benchmark JSONs in {args.folder}")
    run = wandb.init(project=config.WANDB_PROJECT, job_type="inference-sweep", name=Path(args.folder).name)
    columns = list(rows[0])
    run.log({"sweep": wandb.Table(columns=columns, data=[[row[c] for c in columns] for row in rows])})

    variants = sorted({row["variant"] for row in rows})
    for context in sorted({row["context"] for row in rows}):
        # only batches every variant finished, so the lines line up
        by_variant = {v: {r["batch"]: r["decode_ms_per_step"] for r in rows if r["context"] == context and r["variant"] == v} for v in variants}
        batches = sorted(set.intersection(*(set(b) for b in by_variant.values())))
        run.log({f"decode_ms/context_{context}": wandb.plot.line_series(
            xs=batches,
            ys=[[by_variant[v][b] for b in batches] for v in variants],
            keys=variants,
            title=f"Decode ms/step vs batch, context {context}",
            xname="batch size",
        )})
    run.finish()


if __name__ == "__main__":
    main()
