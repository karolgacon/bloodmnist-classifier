#!/usr/bin/env python3
"""Train ResNet-18 (O3)."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.train_cnn import freeze_checkpoint, train_ablation, train_cnn, tune_cnn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-augment", action="store_true", help="Ablation: no augmentation")
    parser.add_argument("--tune", action="store_true", help="Grid search of lr and weight decay on val")
    parser.add_argument("--ablation", action="store_true", help="Train the unaugmented twin of the chosen pair")
    parser.add_argument("--freeze", action="store_true", help="Write best_cnn.pt from the better val variant")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-weights", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--metrics", type=Path, default=None)
    args = parser.parse_args()
    modes = sum(bool(flag) for flag in (args.tune, args.ablation, args.freeze))
    if modes > 1:
        parser.error("choose only one of --tune, --ablation, --freeze")
    if args.tune:
        tune_cnn()
        return
    if args.ablation:
        train_ablation()
        return
    if args.freeze:
        freeze_checkpoint()
        return
    train_cnn(
        epochs=args.epochs,
        use_augmentation=not args.no_augment,
        output_weights=args.output_weights,
        lr=args.lr,
        weight_decay=args.weight_decay,
        log_path=args.log,
        metrics_path=args.metrics,
    )


if __name__ == "__main__":
    main()
