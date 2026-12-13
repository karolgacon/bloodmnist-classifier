"""Grad-CAM on the last spatial block of ResNet-18."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.data.datasets import get_val_test_transform
from src.explain.inference import load_cnn, prepare_image


def gradcam(model, image_tensor, class_id: int | None = None, target_layer=None):
    """Return a normalized H×W heatmap and the class whose logit was explained."""
    if image_tensor.ndim != 3:
        raise ValueError("Grad-CAM oczekuje jednego tensora CHW.")
    if target_layer is None:
        target_layer = model.layer4[-1]
    activations = []

    def capture(_layer, _inputs, output):
        activations.append(output)

    handle = target_layer.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            device = next(model.parameters()).device
            batch = image_tensor.detach().unsqueeze(0).to(device).requires_grad_(True)
            logits = model(batch)
            if class_id is None:
                class_id = int(logits[0].argmax().item())
            if not 0 <= class_id < logits.shape[1]:
                raise ValueError(f"Klasa poza zakresem: {class_id}")
            activation = activations[-1]
            gradient, = torch.autograd.grad(logits[0, class_id], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * activation).sum(dim=1, keepdim=True).relu()
            heatmap = F.interpolate(
                heatmap, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
            )[0, 0].detach()
            heatmap -= heatmap.min()
            maximum = heatmap.max()
            if maximum > 0:
                heatmap /= maximum
            return heatmap.cpu().numpy(), class_id
    finally:
        handle.remove()


def overlay_gradcam(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Blend the heatmap proportionally to its intensity."""
    from matplotlib import colormaps

    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    colors = colormaps["inferno"](heatmap)[..., :3]
    alpha = 0.6 * heatmap[..., None]
    overlay = ((1 - alpha) * pixels + alpha * colors) * 255
    return Image.fromarray(overlay.round().astype(np.uint8))


def generate_gradcam(
    image_path: Path | None = None,
    output_path: Path | None = None,
) -> Image.Image:
    """Explain one uploaded image with the frozen project CNN."""
    if image_path is None:
        raise ValueError("Podaj ścieżkę obrazu wejściowego.")
    with Image.open(image_path) as source:
        image = prepare_image(source)
    heatmap, _ = gradcam(load_cnn(), get_val_test_transform()(image))
    overlay = overlay_gradcam(image, heatmap)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(output_path)
    return overlay
