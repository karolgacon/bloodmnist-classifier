#!/usr/bin/env python3
"""Score the frozen project CNN once during D20 and save predictions for O4."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import RANDOM_SEED, RESULTS_DIR
from src.data.load import load_numpy_split
from src.evaluation.metrics import build_metrics_record, compute_metrics, save_metrics_json
from src.explain.inference import CNN_WEIGHTS, cnn_probabilities, load_cnn


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=CNN_WEIGHTS)
    parser.add_argument("--hyperparameters", type=Path, required=True, help="JSON konfiguracji zamrożonej w D17.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--confirm-d20", action="store_true")
    args = parser.parse_args()
    if not args.confirm_d20:
        parser.error("Ewaluacja wymaga zespołowego zatwierdzenia D20.")
    output = RESULTS_DIR / "cnn_resnet18.json"
    predictions = RESULTS_DIR / "test_predictions" / "cnn_resnet18.npy"
    if output.exists() or predictions.exists():
        parser.error("Artefakt D20 dla CNN już istnieje. Sprawdź zapis ewaluacji przed wznowieniem.")
    hyperparameters = json.loads(args.hyperparameters.read_text(encoding="utf-8"))
    if not isinstance(hyperparameters, dict) or not hyperparameters:
        parser.error("Plik hiperparametrów musi zawierać konfigurację CNN jako obiekt JSON.")
    model = load_cnn(args.weights)
    images, labels = load_numpy_split("test")
    proba = cnn_probabilities(model, images)
    predicted = proba.argmax(axis=1)
    record = build_metrics_record(
        "resnet18", "test", hyperparameters, compute_metrics(labels, predicted, proba), seed=args.seed
    )
    predictions.parent.mkdir(parents=True, exist_ok=True)
    np.save(predictions, predicted, allow_pickle=False)
    save_metrics_json(record, str(output))
    print(output)


if __name__ == "__main__":
    main()
