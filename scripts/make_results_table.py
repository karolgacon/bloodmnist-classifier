#!/usr/bin/env python3
"""Merge metrics JSON into leaderboard.csv (O4)."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR
from src.evaluation.leaderboard import METRICS, SPLIT_LABELS, load_records, ranked_records
from src.evaluation.plots import plot_metric_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--split", choices=SPLIT_LABELS)
    args = parser.parse_args()
    try:
        records = load_records(args.results_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    split = args.split or ("test" if ranked_records(records, "test") else "val")
    ranked = ranked_records(records, split)
    if not ranked:
        parser.error(f"Brak metryk dla zbioru {split} w {args.results_dir}.")

    output = args.results_dir / "leaderboard.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "model_name", "split", *METRICS])
        for rank, record in enumerate(ranked, start=1):
            writer.writerow([rank, record["model_name"], split, *(record["metrics"][key] for key in METRICS)])
    plot_metric_comparison(
        {record["model_name"]: record["metrics"]["f1_macro"] for record in ranked},
        args.figures_dir / f"leaderboard_f1_macro_{split}.png",
        title=f"Macro F1 — {SPLIT_LABELS[split].lower()}",
    )
    print(f"{output} ({split}, {len(ranked)} modeli)")


if __name__ == "__main__":
    main()
