"""CNN training loop. Implemented by O3."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
from pathlib import Path
from typing import Optional

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from src.config import (
    CNN_BATCH_SIZE,
    CNN_EARLY_STOPPING_PATIENCE,
    CNN_EPOCHS,
    CNN_LR,
    CNN_WEIGHT_DECAY,
    MODELS_DIR,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_DIR,
    FIGURES_DIR,
)
from src.evaluation.metrics import build_metrics_record, compute_metrics, save_metrics_json
from src.models.resnet import build_resnet18

# Nine pairs: three learning rates times three weight decays. Cap in the plan is 30.
GRID_LR = (1e-4, 1e-3, 1e-2)
GRID_WEIGHT_DECAY = (1e-5, 1e-4, 1e-3)

CANONICAL_WEIGHTS = MODELS_DIR / "cnn_aug.pt"
CANONICAL_LOG = RESULTS_DIR / "val" / "cnn_train_log.csv"
CANONICAL_METRICS = RESULTS_DIR / "val" / "cnn_resnet18.json"
PLAIN_WEIGHTS = MODELS_DIR / "cnn_no_aug.pt"
PLAIN_LOG = RESULTS_DIR / "val" / "cnn_train_log_no_aug.csv"
PLAIN_METRICS = RESULTS_DIR / "val" / "cnn_resnet18_no_aug.json"
TUNING_PATH = RESULTS_DIR / "cnn_tuning.json"
FROZEN_CONFIG_PATH = RESULTS_DIR / "cnn_frozen_config.json"
FROZEN_WEIGHTS = MODELS_DIR / "best_cnn.pt"
LEARNING_CURVE_PATH = FIGURES_DIR / "cnn_learning_curves.png"
TRIAL_DIR = RESULTS_DIR / "val" / "cnn_trials"
TRIAL_WEIGHTS = MODELS_DIR / "cnn_trials"


class EarlyStopping:
    """Keep the weights from the epoch with the lowest validation loss."""

    def __init__(self, patience: int):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        self.patience = patience
        self.best_loss = float("inf")
        self.best_epoch = 0
        self._since_best = 0
        self.best_state: dict | None = None

    def update(self, epoch: int, val_loss: float, model: nn.Module) -> bool:
        """Return True when training should stop."""
        if val_loss < self.best_loss:
            self.best_loss = float(val_loss)
            self.best_epoch = epoch
            self._since_best = 0
            self.best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            self._since_best += 1
        return self._since_best >= self.patience


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _rel(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _train_val_loaders(batch_size: int, augment: bool, seed: int):
    """Train and validation loaders. The third loader from O1 is not iterated."""
    from src.data.datasets import get_dataloaders

    train_loader, val_loader, _unused = get_dataloaders(
        batch_size=batch_size,
        num_workers=0,
        download=True,
        augment=augment,
        seed=seed,
    )
    del _unused
    return train_loader, val_loader


def _epoch_loss(model, loader, criterion, optimizer, device: torch.device, train: bool) -> float:
    model.train(train)
    total = 0.0
    seen = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if train:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.inference_mode():
                loss = criterion(model(images), labels)
        batch = images.shape[0]
        total += float(loss.item()) * batch
        seen += batch
    if seen == 0:
        raise RuntimeError("loader yielded no samples")
    return total / seen


def _collect_probabilities(model, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    labels = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device, non_blocking=True))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(labels), np.concatenate(probabilities)


def _write_log(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_cnn(
    epochs: Optional[int] = None,
    use_augmentation: bool = True,
    output_weights: Optional[Path] = None,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    log_path: Optional[Path] = None,
    metrics_path: Optional[Path] = None,
    patience: Optional[int] = None,
    seed: int = RANDOM_SEED,
) -> dict:
    """Train ResNet-18; early stopping on val loss."""
    epochs = CNN_EPOCHS if epochs is None else epochs
    lr = CNN_LR if lr is None else lr
    weight_decay = CNN_WEIGHT_DECAY if weight_decay is None else weight_decay
    patience = CNN_EARLY_STOPPING_PATIENCE if patience is None else patience
    if use_augmentation:
        output_weights = CANONICAL_WEIGHTS if output_weights is None else output_weights
        log_path = CANONICAL_LOG if log_path is None else log_path
        metrics_path = CANONICAL_METRICS if metrics_path is None else metrics_path
    else:
        output_weights = PLAIN_WEIGHTS if output_weights is None else output_weights
        log_path = PLAIN_LOG if log_path is None else log_path
        metrics_path = PLAIN_METRICS if metrics_path is None else metrics_path

    _seed_everything(seed)
    device = _device()
    model = build_resnet18(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loader, val_loader = _train_val_loaders(CNN_BATCH_SIZE, use_augmentation, seed)
    stopper = EarlyStopping(patience)
    rows: list[dict] = []

    print(
        f"device={device} augment={use_augmentation} lr={lr} weight_decay={weight_decay} "
        f"max_epochs={epochs} patience={patience} seed={seed}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        train_loss = _epoch_loss(model, train_loader, criterion, optimizer, device, train=True)
        val_loss = _epoch_loss(model, val_loader, criterion, optimizer, device, train=False)
        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "weight_decay": weight_decay,
                "augment": int(use_augmentation),
            }
        )
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError(f"non-finite loss at epoch {epoch}")
        stop = stopper.update(epoch, val_loss, model)
        print(
            f"epoch={epoch}/{epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
            f"best_epoch={stopper.best_epoch} best_val_loss={stopper.best_loss:.6f}",
            flush=True,
        )
        if stop:
            break

    if stopper.best_state is None:
        raise RuntimeError("early stopping did not observe a validation loss")
    model.load_state_dict(stopper.best_state)
    output_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stopper.best_state, output_weights)
    _write_log(log_path, rows)

    y_true, y_proba = _collect_probabilities(model, val_loader, device)
    hyperparameters = {
        "architecture": "resnet18_28",
        "optimizer": "Adam",
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": CNN_BATCH_SIZE,
        "max_epochs": epochs,
        "epochs_ran": rows[-1]["epoch"],
        "best_epoch": stopper.best_epoch,
        "best_val_loss": stopper.best_loss,
        "early_stopping_patience": patience,
        "augment": use_augmentation,
        "weights_path": _rel(output_weights),
        "log_path": _rel(log_path),
        "metrics_path": _rel(metrics_path),
    }
    record = build_metrics_record(
        "resnet18",
        "val",
        hyperparameters,
        compute_metrics(y_true, y_proba.argmax(axis=1), y_proba),
        seed=seed,
    )
    save_metrics_json(record, str(metrics_path))
    print(
        f"saved={_rel(output_weights)} best_epoch={stopper.best_epoch} "
        f"f1_macro={record['metrics']['f1_macro']:.6f}",
        flush=True,
    )
    return record


def _slug(lr: float, weight_decay: float) -> str:
    return f"lr_{lr:.1e}_wd_{weight_decay:.1e}".replace(".", "p").replace("-", "m").replace("+", "")


def _same_pair(record: dict, lr: float, weight_decay: float, augment: bool, seed: int) -> bool:
    hp = record["hyperparameters"]
    return (
        record.get("split") == "val"
        and bool(hp.get("augment")) is augment
        and math.isclose(float(hp["lr"]), float(lr), rel_tol=0, abs_tol=1e-12)
        and math.isclose(float(hp["weight_decay"]), float(weight_decay), rel_tol=0, abs_tol=1e-12)
        and int(hp["max_epochs"]) == int(CNN_EPOCHS)
        and int(record["seed"]) == int(seed)
    )


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _trial_summary(record: dict) -> dict:
    hp = record["hyperparameters"]
    summary = {
        "lr": hp["lr"],
        "weight_decay": hp["weight_decay"],
        "split": record["split"],
        "f1_macro": record["metrics"]["f1_macro"],
        "val_loss": hp["best_val_loss"],
        "best_epoch": hp["best_epoch"],
        "augment": hp["augment"],
        "metrics_path": hp.get("metrics_path"),
        "weights_path": hp["weights_path"],
        "log_path": hp["log_path"],
        "seed": record["seed"],
    }
    if summary["split"] != "val":
        raise RuntimeError("tuning records must stay on val")
    return summary


def _publish(record: dict, weights: Path, log: Path, metrics: Path, published_weights: Path, published_log: Path) -> dict:
    published = json.loads(json.dumps(record))
    published_weights.parent.mkdir(parents=True, exist_ok=True)
    published_log.parent.mkdir(parents=True, exist_ok=True)
    if weights.resolve() != published_weights.resolve():
        shutil.copyfile(weights, published_weights)
    if log.resolve() != published_log.resolve():
        shutil.copyfile(log, published_log)
    published["hyperparameters"]["weights_path"] = _rel(published_weights)
    published["hyperparameters"]["log_path"] = _rel(published_log)
    published["hyperparameters"]["metrics_path"] = _rel(metrics)
    save_metrics_json(published, str(metrics))
    return published


def tune_cnn(seed: int = RANDOM_SEED) -> dict:
    """Grid search of learning rate and weight decay. Selection uses validation macro F1."""
    if len(GRID_LR) * len(GRID_WEIGHT_DECAY) > 30:
        raise RuntimeError("search grid exceeds 30 trials")
    TRIAL_DIR.mkdir(parents=True, exist_ok=True)
    TRIAL_WEIGHTS.mkdir(parents=True, exist_ok=True)
    summaries = []
    for lr in GRID_LR:
        for weight_decay in GRID_WEIGHT_DECAY:
            slug = _slug(lr, weight_decay)
            metrics_path = TRIAL_DIR / f"{slug}.json"
            weights_path = TRIAL_WEIGHTS / f"{slug}.pt"
            log_path = TRIAL_DIR / f"{slug}.csv"
            if (
                not metrics_path.is_file()
                and CANONICAL_METRICS.is_file()
                and _same_pair(_load_json(CANONICAL_METRICS), lr, weight_decay, True, seed)
            ):
                canonical = _load_json(CANONICAL_METRICS)
                shutil.copyfile(PROJECT_ROOT / canonical["hyperparameters"]["weights_path"], weights_path)
                shutil.copyfile(CANONICAL_LOG, log_path)
                canonical["hyperparameters"]["weights_path"] = _rel(weights_path)
                canonical["hyperparameters"]["log_path"] = _rel(log_path)
                canonical["hyperparameters"]["metrics_path"] = _rel(metrics_path)
                save_metrics_json(canonical, str(metrics_path))
            if not metrics_path.is_file():
                train_cnn(
                    use_augmentation=True,
                    lr=lr,
                    weight_decay=weight_decay,
                    output_weights=weights_path,
                    log_path=log_path,
                    metrics_path=metrics_path,
                    seed=seed,
                )
            record = _load_json(metrics_path)
            record["hyperparameters"]["metrics_path"] = _rel(metrics_path)
            save_metrics_json(record, str(metrics_path))
            summary = _trial_summary(record)
            summaries.append(summary)
            _write_tuning(summaries)
    best = max(summaries, key=lambda item: (item["f1_macro"], -item["val_loss"]))
    winner = _load_json(PROJECT_ROOT / best["metrics_path"])
    published = _publish(
        winner,
        PROJECT_ROOT / best["weights_path"],
        PROJECT_ROOT / best["log_path"],
        CANONICAL_METRICS,
        CANONICAL_WEIGHTS,
        CANONICAL_LOG,
    )
    best = _trial_summary(published)
    best["metrics_path"] = _rel(CANONICAL_METRICS)
    _write_tuning(summaries, best)
    print(
        f"selected lr={best['lr']} weight_decay={best['weight_decay']} f1_macro={best['f1_macro']:.6f}",
        flush=True,
    )
    return best


def _write_tuning(summaries: list[dict], best: dict | None = None) -> None:
    if any(item["split"] != "val" for item in summaries):
        raise RuntimeError("tuning records must stay on val")
    if best is None and TUNING_PATH.is_file():
        current = _load_json(TUNING_PATH)
        best = current.get("best")
    payload = {
        "search": "grid",
        "selection_metric": "f1_macro",
        "max_trials": 30,
        "space": {"lr": list(GRID_LR), "weight_decay": list(GRID_WEIGHT_DECAY)},
        "trials": summaries,
        "best": best,
    }
    TUNING_PATH.parent.mkdir(parents=True, exist_ok=True)
    TUNING_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def train_ablation(seed: int = RANDOM_SEED) -> dict:
    """Train the unaugmented twin of the pair chosen on the augmented grid."""
    if not TUNING_PATH.is_file():
        raise RuntimeError("missing tuning file")
    best = _load_json(TUNING_PATH)["best"]
    if not best:
        raise RuntimeError("tuning file has no chosen pair")
    plain = train_cnn(
        use_augmentation=False,
        lr=float(best["lr"]),
        weight_decay=float(best["weight_decay"]),
        output_weights=PLAIN_WEIGHTS,
        log_path=PLAIN_LOG,
        metrics_path=PLAIN_METRICS,
        seed=seed,
    )
    augmented = _load_json(CANONICAL_METRICS)
    sentence = _selection_sentence(
        float(augmented["metrics"]["f1_macro"]),
        float(plain["metrics"]["f1_macro"]),
        float(augmented["metrics"]["f1_macro"]) >= float(plain["metrics"]["f1_macro"]),
    )
    tuning = _load_json(TUNING_PATH)
    tuning["checkpoint_sentence"] = sentence
    TUNING_PATH.write_text(json.dumps(tuning, indent=2, ensure_ascii=False), encoding="utf-8")
    print(sentence, flush=True)
    return plain


def plot_learning_curves(log_path: Path = CANONICAL_LOG, figure_path: Path = LEARNING_CURVE_PATH) -> Path:
    """Draw train and validation loss from a training log."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with log_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    train_loss = [float(row["train_loss"]) for row in rows]
    val_loss = [float(row["val_loss"]) for row in rows]
    best_index = min(range(len(val_loss)), key=lambda index: val_loss[index])
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_loss, label="Zbiór treningowy")
    ax.plot(epochs, val_loss, label="Zbiór walidacyjny")
    ax.axvline(epochs[best_index], color="0.4", linestyle="--", label=f"Najlepsza epoka ({epochs[best_index]})")
    ax.set_xlabel("Epoka")
    ax.set_ylabel("Strata")
    ax.set_title("Krzywe uczenia ResNet-18")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_path, dpi=120)
    plt.close(fig)
    return figure_path


def _selection_sentence(augmented_f1: float, plain_f1: float, choose_augmented: bool) -> str:
    if choose_augmented:
        return (
            "Jako models/best_cnn.pt zapisano wariant z augmentacją, "
            f"ponieważ na walidacji miał wyższe macro F1 ({augmented_f1:.3f} wobec {plain_f1:.3f})."
        )
    return (
        "Jako models/best_cnn.pt zapisano wariant bez augmentacji, "
        f"ponieważ na walidacji miał wyższe macro F1 ({plain_f1:.3f} wobec {augmented_f1:.3f})."
    )


def freeze_checkpoint(seed: int = RANDOM_SEED) -> dict:
    """Copy the better ablation variant to best_cnn.pt and re-score it on val."""
    augmented = _load_json(CANONICAL_METRICS)
    plain = _load_json(PLAIN_METRICS)
    for record in (augmented, plain):
        if record.get("split") != "val":
            raise RuntimeError("freeze expects validation records")
    aug_hp = augmented["hyperparameters"]
    plain_hp = plain["hyperparameters"]
    for key in ("lr", "weight_decay", "architecture"):
        if aug_hp[key] != plain_hp[key]:
            raise RuntimeError(f"ablation records differ in {key}")
    if augmented["seed"] != plain["seed"] or augmented["seed"] != seed:
        raise RuntimeError("ablation records do not share the training seed")
    augmented_f1 = float(augmented["metrics"]["f1_macro"])
    plain_f1 = float(plain["metrics"]["f1_macro"])
    choose_augmented = augmented_f1 >= plain_f1
    chosen = augmented if choose_augmented else plain
    source_weights = PROJECT_ROOT / chosen["hyperparameters"]["weights_path"]
    FROZEN_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_weights, FROZEN_WEIGHTS)
    sentence = _selection_sentence(augmented_f1, plain_f1, choose_augmented)
    config = {
        "model_name": "resnet18",
        "architecture": chosen["hyperparameters"]["architecture"],
        "optimizer": chosen["hyperparameters"]["optimizer"],
        "lr": chosen["hyperparameters"]["lr"],
        "weight_decay": chosen["hyperparameters"]["weight_decay"],
        "batch_size": chosen["hyperparameters"]["batch_size"],
        "max_epochs": chosen["hyperparameters"]["max_epochs"],
        "epochs_ran": chosen["hyperparameters"]["epochs_ran"],
        "best_epoch": chosen["hyperparameters"]["best_epoch"],
        "best_val_loss": chosen["hyperparameters"]["best_val_loss"],
        "early_stopping_patience": chosen["hyperparameters"]["early_stopping_patience"],
        "augment": chosen["hyperparameters"]["augment"],
        "seed": chosen["seed"],
        "selection_metric": "f1_macro",
        "checkpoint": _rel(FROZEN_WEIGHTS),
        "metrics_record": _rel(CANONICAL_METRICS if choose_augmented else PLAIN_METRICS),
        "selection_note": sentence,
    }
    FROZEN_CONFIG_PATH.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    if TUNING_PATH.is_file():
        tuning = _load_json(TUNING_PATH)
        tuning["checkpoint_sentence"] = sentence
        TUNING_PATH.write_text(json.dumps(tuning, indent=2, ensure_ascii=False), encoding="utf-8")
    checked = _rescore_saved_weights(FROZEN_WEIGHTS, seed)
    for key, value in chosen["metrics"].items():
        if value is None and checked["metrics"][key] is None:
            continue
        if abs(float(value) - float(checked["metrics"][key])) > 1e-4:
            raise RuntimeError(f"rescore mismatch for {key}")
    if chosen["confusion_matrix"] != checked["confusion_matrix"]:
        raise RuntimeError("rescore confusion matrix mismatch")
    plot_learning_curves(PROJECT_ROOT / chosen["hyperparameters"]["log_path"], LEARNING_CURVE_PATH)
    print(sentence, flush=True)
    return config


def _rescore_saved_weights(weights_path: Path, seed: int) -> dict:
    from src.explain.inference import load_cnn

    _seed_everything(seed)
    device = _device()
    model = load_cnn(weights_path).to(device)
    _, val_loader = _train_val_loaders(CNN_BATCH_SIZE, augment=False, seed=seed)
    y_true, y_proba = _collect_probabilities(model, val_loader, device)
    return build_metrics_record(
        "resnet18",
        "val",
        {"checkpoint": _rel(weights_path)},
        compute_metrics(y_true, y_proba.argmax(axis=1), y_proba),
        seed=seed,
    )


def predict_proba(image_tensor, *, weights_path: Optional[Path] = None) -> dict[int, float]:
    """Inference for Streamlit: class index -> probability."""
    from src.explain.inference import load_cnn

    if image_tensor.ndim != 3:
        raise ValueError("predict_proba expects one CHW tensor")
    model = load_cnn() if weights_path is None else load_cnn(weights_path)
    device = next(model.parameters()).device
    batch = image_tensor.detach().unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = model(batch).softmax(dim=1)[0].detach().cpu()
    if probabilities.numel() != NUM_CLASSES:
        raise RuntimeError("model did not return one probability per class")
    return {index: float(probabilities[index]) for index in range(NUM_CLASSES)}
