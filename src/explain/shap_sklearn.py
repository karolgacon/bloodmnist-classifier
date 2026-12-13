"""Explain the best classical model in the fitted PCA feature space."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES_PL, FIGURES_DIR, NUM_CLASSES, RANDOM_SEED
from src.data.load import load_numpy_split
from src.models.train_sklearn import BEST_MODEL_PATH, load_best_sklearn


def run_shap_analysis(
    output_dir: Path,
    model_path: Path = BEST_MODEL_PATH,
    sample_size: int = 16,
    nsamples: int = 256,
) -> None:
    """Kernel SHAP of predict_proba; background from train, explanations on val."""
    import shap

    pipeline = load_best_sklearn(model_path)
    features = pipeline.named_steps["features"]
    if "pca" not in features.named_steps:
        raise ValueError("Analiza SHAP wymaga wytrenowanego potoku ze składowymi PCA.")
    classifier = pipeline.named_steps["model"]
    train_images, train_labels = load_numpy_split("train")
    val_images, _ = load_numpy_split("val")
    if not 1 <= sample_size <= len(val_images) or nsamples < 2:
        raise ValueError("Podaj liczbę obrazów walidacyjnych w zakresie zbioru i nsamples ≥ 2.")
    rng = np.random.default_rng(RANDOM_SEED)
    background_ids = [rng.choice(np.flatnonzero(train_labels == label)) for label in range(NUM_CLASSES)]
    val_ids = rng.choice(len(val_images), size=sample_size, replace=False)
    background = features.transform(train_images[background_ids])
    samples = features.transform(val_images[val_ids])
    probabilities = classifier.predict_proba(samples)

    # KernelExplainer samples coalitions using NumPy's global RNG.
    state = np.random.get_state()
    try:
        np.random.seed(RANDOM_SEED)
        explainer = shap.KernelExplainer(classifier.predict_proba, background)
        values = explainer.shap_values(samples, nsamples=nsamples, l1_reg="num_features(10)")
    finally:
        np.random.set_state(state)
    if isinstance(values, list):  # SHAP 0.44 returns one array per output class.
        values = np.stack(values, axis=-1)
    values = np.asarray(values)
    importance = np.abs(values).mean(axis=(0, 2))
    feature_names = [f"PC{i + 1}" for i in range(len(importance))]
    ranked = np.argsort(-importance, kind="stable")

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "shap_importance.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["component", "mean_abs_shap"])
        writer.writerows((feature_names[i], importance[i]) for i in ranked)
    scores = {feature_names[i]: float(importance[i]) for i in ranked[:12]}
    _plot_shap(scores, output_dir / "shap_importance.png", "Średnie |SHAP| na walidacji")

    expected = np.asarray(explainer.expected_value)
    with (output_dir / "shap_examples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["val_index", "predicted_class", "base_probability", "probability", "component", "shap"])
        for sample, val_id in enumerate(val_ids):
            column = probabilities[sample].argmax()
            label = CLASS_NAMES_PL[int(classifier.classes_[column])]
            writer.writerows(
                (val_id, label, expected[column], probabilities[sample, column], name, contribution)
                for name, contribution in zip(feature_names, values[sample, :, column])
            )


def _plot_shap(scores: dict[str, float], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.eda import BAR_COLOR, _save, _style_axes

    pairs = list(reversed(list(scores.items())))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([name for name, _ in pairs], [value for _, value in pairs], color=BAR_COLOR)
    ax.set_xlabel("Średni bezwzględny wkład w prawdopodobieństwo")
    ax.set_title(title, loc="left")
    _style_axes(ax, grid_axis="x")
    fig.tight_layout()
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=BEST_MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR / "errors" / "val" / "shap")
    parser.add_argument("--sample-size", type=int, default=16)
    parser.add_argument("--nsamples", type=int, default=256)
    args = parser.parse_args()
    run_shap_analysis(args.output_dir, args.model_path, args.sample_size, args.nsamples)


if __name__ == "__main__":
    main()
