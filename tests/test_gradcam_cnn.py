"""Grad-CAM on the frozen project ResNet-18. Skips when the local checkpoint is absent."""
from __future__ import annotations

import pytest
import torch
from PIL import Image

from src.data.datasets import get_val_test_transform
from src.data.load import load_numpy_split
from src.explain.gradcam import gradcam, overlay_gradcam
from src.explain.inference import CNN_WEIGHTS, load_cnn


@pytest.fixture(scope="module")
def project_cnn():
    if not CNN_WEIGHTS.is_file():
        pytest.skip("Brak lokalnego models/best_cnn.pt")
    return load_cnn(CNN_WEIGHTS)


def test_project_map_matches_prediction_and_releases_hook(project_cnn):
    images, _labels = load_numpy_split("val")
    image = Image.fromarray(images[0])
    tensor = get_val_test_transform()(image)
    heatmap, class_id = gradcam(project_cnn, tensor)
    assert heatmap.shape == (28, 28)
    assert float(heatmap.min()) >= 0
    assert float(heatmap.max()) == pytest.approx(1)
    assert not project_cnn.layer4[-1]._forward_hooks
    with torch.inference_mode():
        predicted = int(project_cnn(tensor.unsqueeze(0)).argmax(dim=1))
    assert class_id == predicted
    overlay = overlay_gradcam(image, heatmap)
    assert overlay.size == (28, 28)
    assert overlay.mode == "RGB"


def test_project_map_can_explain_another_class(project_cnn):
    images, _labels = load_numpy_split("val")
    tensor = get_val_test_transform()(Image.fromarray(images[1]))
    with torch.inference_mode():
        predicted = int(project_cnn(tensor.unsqueeze(0)).argmax(dim=1))
    other = (predicted + 1) % 8
    heatmap, class_id = gradcam(project_cnn, tensor, other)
    assert class_id == other
    assert heatmap.shape == (28, 28)
    assert not project_cnn.layer4[-1]._forward_hooks
