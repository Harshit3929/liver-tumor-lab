"""Synthetic correctness exercise, never a medical performance benchmark."""
from __future__ import annotations

import numpy as np
import torch

from .model import SegmentationLoss, SegmentationModel
from .train import atomic_checkpoint, restore_rng, rng_state


def phantom(shape=(96, 96, 48)):
    x, y, z = np.indices(shape, dtype=np.float32)
    x, y, z = (x / shape[0] - 0.5), (y / shape[1] - 0.5), (z / shape[2] - 0.5)
    body = (x / 0.44)**2 + (y / 0.36)**2 < 1
    liver = ((x - 0.13) / 0.24)**2 + (y / 0.23)**2 + (z / 0.35)**2 < 1
    tumor = ((x - 0.18) / 0.07)**2 + ((y - 0.05) / 0.07)**2 + ((z - 0.04) / 0.10)**2 < 1
    labels = np.zeros(shape, dtype=np.uint8)
    labels[liver] = 1
    labels[tumor & liver] = 2
    rng = np.random.default_rng(42)
    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[body] = 20
    ct[liver] = 100
    ct[tumor & liver] = 35
    ct += rng.normal(0, 3, shape).astype(np.float32)
    return ct, labels


def smoke(output, steps=20):
    from pathlib import Path
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = SegmentationModel(base=8)
    criterion = SegmentationLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    x = torch.zeros(2, 5, 32, 32)
    y = torch.zeros(2, 32, 32, dtype=torch.long)
    x[:, :, 5:27, 5:27] = 0.7
    y[:, 5:27, 5:27] = 1
    x[:, :, 13:20, 13:20] = 0.3
    y[:, 13:20, 13:20] = 2
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not losses[-1] < losses[0] * 0.8:
        raise AssertionError(f"Tiny-set learning check failed: {losses[0]} -> {losses[-1]}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng_state()}
    atomic_checkpoint(output / "synthetic_resume.pt", state)
    state = torch.load(output / "synthetic_resume.pt", weights_only=True)
    restored = SegmentationModel(base=8)
    restored.load_state_dict(state["model"])
    restore_rng(state["rng"])
    torch.testing.assert_close(model(x), restored(x))
    result = {"synthetic_only": True, "steps": steps, "first_loss": losses[0], "last_loss": losses[-1],
              "checkpoint_roundtrip": True, "clinical_accuracy_measured": False}
    from .utils import json_write
    json_write(output / "smoke.json", result)
    print(result, flush=True)
    return result
