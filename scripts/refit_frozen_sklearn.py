#!/usr/bin/env python3
"""Rebuild the four frozen O2 pipelines on train from the committed CV results."""
import json
import shutil
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR, RANDOM_SEED
from src.data.load import load_numpy_split
from src.models.train_sklearn import BASELINE_NAME, BEST_MODEL_PATH, MODEL_NAMES, TUNING_PATH, _model_spec


def main() -> None:
    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8"))
    best = tuning["best_model"]
    if best not in MODEL_NAMES:
        raise ValueError(f"Nieznany model wybrany w wynikach CV: {best}")

    pipelines = {}
    for name in (BASELINE_NAME, *MODEL_NAMES):
        parameters = tuning[name]["best_params"]
        if name != BASELINE_NAME and (not tuning[name]["tuned"] or not parameters):
            raise ValueError(f"Brak zamrożonych hiperparametrów dla {name}")
        model = _model_spec(name)["pipeline"].set_params(**parameters)
        if name == "svm_rbf":
            model.set_params(model__probability=True)
        pipelines[name] = model

    images, labels = load_numpy_split("train")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, model in pipelines.items():
        path = MODELS_DIR / f"sklearn_{name}.joblib"
        model.fit(images, labels)
        joblib.dump(model, path)
        print(f"{name} (seed {RANDOM_SEED}) → {path.name}", flush=True)
    shutil.copyfile(MODELS_DIR / f"sklearn_{best}.joblib", BEST_MODEL_PATH)


if __name__ == "__main__":
    main()
