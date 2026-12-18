#!/usr/bin/env python3
"""Confusion matrix, directional error pairs and image galleries."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES_PL, FIGURES_DIR, NUM_CLASSES, RANDOM_SEED, RESULTS_DIR
from src.data.datasets import get_val_test_transform
from src.data.eda import _save
from src.data.load import load_numpy_split
from src.evaluation.plots import plot_confusion_matrix
from src.explain.gradcam import gradcam, overlay_gradcam
from src.explain.inference import cnn_probabilities, load_cnn, sklearn_probabilities
from src.models.train_sklearn import TUNING_PATH, load_best_sklearn


def ranked_pairs(labels, predicted):
    """Return all nonzero off-diagonal cells in descending count order."""
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(labels, predicted, labels=range(NUM_CLASSES))
    pairs = [
        (i, j, int(cm[i, j]), cm[i, j] / cm[i].sum())
        for i in range(NUM_CLASSES)
        for j in range(NUM_CLASSES)
        if i != j and cm[i, j] > 0
    ]
    return sorted(pairs, key=lambda pair: (-pair[2], pair[0], pair[1]))


def select_examples(labels, predicted, pairs):
    """Take up to 9 errors across common pairs and 3 correct examples."""
    rng = np.random.default_rng(RANDOM_SEED)
    errors = []
    for actual, guess, _, _ in pairs[:9]:
        pool = np.flatnonzero((labels == actual) & (predicted == guess))
        errors.append(int(rng.choice(pool)))
    remainder = np.setdiff1d(np.flatnonzero(labels != predicted), errors)
    errors.extend(rng.choice(remainder, size=min(9 - len(errors), len(remainder)), replace=False).tolist())
    correct = np.flatnonzero(labels == predicted)
    return errors, rng.choice(correct, size=min(3, len(correct)), replace=False).tolist()


def plot_gallery(images, labels, predicted, indices, output, title, model=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not indices:
        fig, ax = plt.subplots(figsize=(7, 1.8))
        ax.axis("off")
        ax.set_title(title, loc="left")
        ax.text(0.5, 0.4, "Brak przykładów w tej grupie", ha="center")
        _save(fig, output)
        return
    columns = min(3, len(indices))
    rows = (len(indices) + columns - 1) // columns
    fig = plt.figure(figsize=(3.7 * columns, 2.7 * rows + 0.45), layout="constrained")
    grid = fig.add_gridspec(rows, columns)
    fig.suptitle(title, x=0.02, ha="left")
    transform = get_val_test_transform() if model is not None else None
    for position, index in enumerate(indices):
        image = Image.fromarray(images[index])
        panels = [image]
        if model is not None:
            heatmap, _ = gradcam(model, transform(image), int(predicted[index]))
            panels.append(overlay_gradcam(image, heatmap))
        subgrid = grid[position // columns, position % columns].subgridspec(1, len(panels))
        for panel_idx, panel in enumerate(panels):
            ax = fig.add_subplot(subgrid[0, panel_idx])
            ax.imshow(panel, interpolation="nearest")
            ax.axis("off")
            if panel_idx == 0:
                ax.set_title(f"#{index}  {CLASS_NAMES_PL[labels[index]]}\n→ {CLASS_NAMES_PL[predicted[index]]}", loc="left", fontsize=8)
            else:
                ax.set_title("Grad-CAM", fontsize=8)
    _save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--model", choices=("sklearn", "cnn"), default="sklearn")
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR / "errors")
    args = parser.parse_args()

    tuning = json.loads(TUNING_PATH.read_text(encoding="utf-8")) if args.model == "sklearn" else {}
    name = f"sklearn_{tuning['best_model']}" if args.model == "sklearn" else "cnn_resnet18"
    snapshot = RESULTS_DIR / "test_predictions" / f"{name}.npy"
    if args.split == "test" and not snapshot.is_file():
        parser.error(f"Brak predykcji D20: {snapshot}. Najpierw wykonaj ewaluację zespołową.")
    cnn = load_cnn() if args.model == "cnn" else None
    images, labels = load_numpy_split(args.split)
    if args.split == "test":
        predicted = np.load(snapshot, allow_pickle=False)
    elif cnn is not None:
        predicted = cnn_probabilities(cnn, images).argmax(axis=1)
    else:
        predicted = sklearn_probabilities(load_best_sklearn(), images).argmax(axis=1)
    if predicted.shape != labels.shape or predicted.dtype.kind not in "iu" or not np.isin(predicted, range(NUM_CLASSES)).all():
        parser.error("Zapisane predykcje muszą zawierać po jednej etykiecie 0–7 dla każdego obrazu w splicie.")

    if args.split == "test":
        from sklearn.metrics import confusion_matrix

        record_path = RESULTS_DIR / f"{name}.json"
        if not record_path.is_file():
            parser.error(f"Brak rekordu metryk D20: {record_path}.")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        actual = confusion_matrix(labels, predicted, labels=range(NUM_CLASSES))
        if record["split"] != "test" or not np.array_equal(actual, record["confusion_matrix"]):
            parser.error("Predykcje są niezgodne z zachowanym wynikiem D20.")

    output = args.output_dir / args.split / name
    output.mkdir(parents=True, exist_ok=True)
    split_label = "walidacja" if args.split == "val" else "test D20"
    plot_confusion_matrix(
        labels, predicted, output / "confusion_matrix.png", title=f"{name} — {split_label}"
    )
    pairs = ranked_pairs(labels, predicted)
    with (output / "top_pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true_class", "predicted_class", "count", "fraction_of_true_class"])
        writer.writerows((CLASS_NAMES_PL[i], CLASS_NAMES_PL[j], n, share) for i, j, n, share in pairs)
    errors, correct = select_examples(labels, predicted, pairs)
    with (output / "gallery_examples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "true_class", "predicted_class", "correct"])
        writer.writerows(
            (idx, CLASS_NAMES_PL[labels[idx]], CLASS_NAMES_PL[predicted[idx]], labels[idx] == predicted[idx])
            for idx in errors + correct
        )
    plot_gallery(images, labels, predicted, errors, output / "errors.png", f"Błędne predykcje — {split_label}", cnn)
    plot_gallery(images, labels, predicted, correct, output / "correct.png", f"Trafne predykcje — {split_label}", cnn)
    print(output)


if __name__ == "__main__":
    main()
