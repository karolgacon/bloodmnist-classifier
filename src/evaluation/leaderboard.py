"""Read metrics records and rank only models evaluated on the same split."""
import json
import math
from pathlib import Path

from src.config import RESULTS_DIR
from src.evaluation.metrics import REQUIRED_FIELDS

METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "auc_macro_ovr")
SPLIT_LABELS = {"val": "Walidacja", "test": "Test"}


def load_records(results_dir: Path = RESULTS_DIR) -> list[dict]:
    records = {}
    paths = sorted(results_dir.glob("*.json"))
    for split in SPLIT_LABELS:
        paths.extend(sorted((results_dir / split).glob("*.json")))
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or not set(REQUIRED_FIELDS) <= record.keys():
            continue
        split = record["split"]
        if split not in SPLIT_LABELS:
            continue
        if path.parent.name in SPLIT_LABELS and split != path.parent.name:
            raise ValueError(f"Niezgodny split w {path}.")
        if split == "val" and record["model_name"] == "resnet18" and record["hyperparameters"].get("augment") is False:
            record["model_name"] = "resnet18_no_aug"
        key = split, record["model_name"]
        if key in records and record != records[key]:
            raise ValueError(f"Sprzeczne rekordy modelu {key[1]} dla zbioru {split}.")
        for metric in METRICS:
            value = record["metrics"][metric]
            if value is None and metric == "auc_macro_ovr":
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Niepoprawna wartość {metric} w {path}.")
        records[key] = record
    return list(records.values())


def ranked_records(records: list[dict], split: str) -> list[dict]:
    return sorted(
        (record for record in records if record["split"] == split),
        key=lambda record: (-record["metrics"]["f1_macro"], record["model_name"]),
    )
