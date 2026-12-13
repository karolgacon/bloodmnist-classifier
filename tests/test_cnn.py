"""O3 architecture checks. Run from repo root: python -m pytest tests/test_cnn.py"""
from __future__ import annotations

import torch
from torch import nn

from src.models.resnet import build_resnet18


def test_forward_batch_returns_eight_logits():
    model = build_resnet18()
    model.eval()
    logits = model(torch.zeros(2, 3, 28, 28))
    assert logits.shape == (2, 8)
    assert isinstance(model.layer4[-1], nn.Module)


def test_stem_is_3x3_without_maxpool():
    model = build_resnet18(num_classes=8)
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert isinstance(model.maxpool, nn.Identity)
    assert not any(isinstance(module, nn.MaxPool2d) for module in model.modules())


def test_early_stopping_restores_lowest_val_loss():
    from src.models.train_cnn import EarlyStopping

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(1))

    stopper = EarlyStopping(2)
    model = Tiny()
    model.bias.data.fill_(1)
    assert stopper.update(1, 0.5, model) is False
    model.bias.data.fill_(2)
    assert stopper.update(2, 0.4, model) is False
    model.bias.data.fill_(3)
    assert stopper.update(3, 0.9, model) is False
    model.bias.data.fill_(4)
    assert stopper.update(4, 0.8, model) is True
    model.load_state_dict(stopper.best_state)
    assert stopper.best_epoch == 2
    assert float(stopper.best_loss) == 0.4
    assert torch.equal(model.bias.data, torch.tensor([2.0]))


def test_grid_covers_config_defaults_and_cap():
    from src.config import CNN_LR, CNN_WEIGHT_DECAY
    from src.models.train_cnn import GRID_LR, GRID_WEIGHT_DECAY

    assert CNN_LR in GRID_LR
    assert CNN_WEIGHT_DECAY in GRID_WEIGHT_DECAY
    assert 1 <= len(GRID_LR) * len(GRID_WEIGHT_DECAY) <= 30


def test_training_sources_do_not_name_holdout_split():
    import re

    from src.config import PROJECT_ROOT

    pattern = re.compile(r"\btest\b", re.IGNORECASE)
    for rel in ("src/models/train_cnn.py", "scripts/train_cnn.py"):
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert pattern.search(text) is None, rel


def test_predict_proba_sums_to_one(tmp_path):
    from src.models.train_cnn import predict_proba

    path = tmp_path / "weights.pt"
    torch.save(build_resnet18().state_dict(), path)
    probabilities = predict_proba(torch.zeros(3, 28, 28), weights_path=path)
    assert set(probabilities) == set(range(8))
    assert abs(sum(probabilities.values()) - 1) < 1e-5
