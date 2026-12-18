import json

import numpy as np
import pytest
import torch
from torch import nn

from scripts.error_analysis import ranked_pairs, select_examples
from src.evaluation.leaderboard import load_records, ranked_records
from src.evaluation.metrics import build_metrics_record, compute_metrics
from src.explain.gradcam import gradcam


def test_gradcam_targets_logit_and_removes_hook():
    model = nn.Sequential(nn.Conv2d(3, 1, 1, bias=False), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1, 2))
    with torch.no_grad():
        model[0].weight.fill_(1)
        model[3].weight.copy_(torch.tensor([[-1.0], [1.0]]))
        model[3].bias.zero_()
    model.eval().requires_grad_(False)
    image = torch.zeros(3, 28, 28)
    image[:, 8:16, 8:16] = 1
    with torch.no_grad():
        heatmap, target = gradcam(model, image, target_layer=model[0])
        negative, _ = gradcam(model, image, 0, target_layer=model[0])
    assert target == 1
    np.testing.assert_array_equal(heatmap, image[0].numpy())
    assert not negative.any()
    with pytest.raises(ValueError):
        gradcam(model, image, 2, target_layer=model[0])
    assert not model[0]._forward_hooks


def test_leaderboard_keeps_splits_separate(tmp_path):
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    labels = np.arange(8)
    for folder, split, name, predicted in [
        (tmp_path, "test", "svm_rbf", labels),
        (val_dir, "val", "svm_rbf", labels),
        (val_dir, "val", "majority_baseline", np.zeros_like(labels)),
    ]:
        record = build_metrics_record(name, split, {}, compute_metrics(labels, predicted))
        (folder / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "dataset_stats.json").write_text("{}", encoding="utf-8")
    records = load_records(tmp_path)
    assert [r["model_name"] for r in ranked_records(records, "val")] == ["svm_rbf", "majority_baseline"]
    assert [r["model_name"] for r in ranked_records(records, "test")] == ["svm_rbf"]


def test_error_pairs_keep_direction_and_normalize_by_actual_class():
    labels = np.array([0, 0, 0, 1, 1, 2])
    predicted = np.array([1, 1, 0, 0, 1, 2])
    pairs = ranked_pairs(labels, predicted)
    assert pairs == [(0, 1, 2, 2 / 3), (1, 0, 1, 1 / 2)]
    errors, correct = select_examples(labels, predicted, pairs)
    assert sorted(errors) == [0, 1, 3]
    assert sorted(correct) == [2, 4, 5]


def test_leaderboard_distinguishes_cnn_ablation_on_validation(tmp_path):
    val_dir = tmp_path / "val"
    val_dir.mkdir()
    labels = np.arange(8)
    for augment, name, predicted in [
        (True, "cnn_resnet18.json", labels),
        (False, "cnn_resnet18_no_aug.json", np.roll(labels, 1)),
    ]:
        record = build_metrics_record("resnet18", "val", {"augment": augment}, compute_metrics(labels, predicted))
        (val_dir / name).write_text(json.dumps(record), encoding="utf-8")
    assert [r["model_name"] for r in ranked_records(load_records(tmp_path), "val")] == ["resnet18", "resnet18_no_aug"]
