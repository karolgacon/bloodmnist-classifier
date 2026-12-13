"""Inference adapters for the frozen O2/O3 models."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from src.config import CNN_BATCH_SIZE, MODELS_DIR, NUM_CLASSES
from src.data.datasets import get_val_test_transform

CNN_WEIGHTS = MODELS_DIR / "best_cnn.pt"


def prepare_image(image: Image.Image) -> Image.Image:
    """Use one RGB 28×28 input for both branches and for display."""
    return ImageOps.exif_transpose(image).convert("RGB").resize((28, 28))


def load_cnn(path: Path = CNN_WEIGHTS):
    """Load O3 weights (a state dict or checkpoint with a state dict) on CPU."""
    import torch

    from src.models.resnet import build_resnet18

    if not path.is_file():
        raise FileNotFoundError(f"Brak wag CNN: {path.name}")
    model = build_resnet18(num_classes=NUM_CLASSES)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(weights)
    return model.eval()


def cnn_probabilities(model, images: np.ndarray, batch_size: int = CNN_BATCH_SIZE) -> np.ndarray:
    """Inference on raw RGB uint8 images in official split order."""
    import torch

    transform = get_val_test_transform()
    device = next(model.parameters()).device
    with torch.inference_mode():
        batches = []
        for start in range(0, len(images), batch_size):
            batch = torch.stack([transform(Image.fromarray(image)) for image in images[start:start + batch_size]])
            batches.append(model(batch.to(device)).softmax(dim=1).cpu().numpy())
    return np.concatenate(batches)


def sklearn_probabilities(pipeline, images: np.ndarray) -> np.ndarray:
    """Return columns in the class order defined in src/config.py."""
    columns = np.asarray(pipeline.classes_)
    if not np.array_equal(np.sort(columns), np.arange(NUM_CLASSES)):
        raise ValueError("Model scikit-learn musi zawierać wszystkie 8 klas BloodMNIST.")
    return pipeline.predict_proba(images)[:, np.argsort(columns)]
