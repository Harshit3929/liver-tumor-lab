from pathlib import Path

import numpy as np
import pytest
import torch

from liver_tumor.data import source_paths, prepare_evaluation_cache
from liver_tumor.inference import predict_thresholds


def test_relocated_source_uses_explicit_root_and_original_filenames():
    case = {"image": "/kaggle/old/imagesTr/liver_8.nii.gz", "label": "/kaggle/old/labelsTr/liver_8.nii.gz"}
    image, label = source_paths(case, Path("relocated"))
    assert image == Path("relocated/imagesTr/liver_8.nii.gz")
    assert label == Path("relocated/labelsTr/liver_8.nii.gz")
    assert case["image"] == "/kaggle/old/imagesTr/liver_8.nii.gz"


def test_multiple_thresholds_share_one_forward_and_retain_background():
    class FixedProbabilities(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0
        def forward(self, x):
            self.calls += 1
            values = torch.tensor([0.1, 0.5, 0.4]).log()
            return values[None, :, None, None].expand(x.shape[0], 3, *x.shape[-2:])
    model = FixedProbabilities()
    meta = {"shape": [20, 20, 3], "crop": [2, 18, 2, 18], "spacing": [1, 1, 1]}
    inputs = np.zeros((3, 16, 16), np.float16)
    outputs = predict_thresholds(model, inputs, meta, torch.device("cpu"), thresholds=(0.5, 0.35), batch_size=3)
    assert model.calls == 1
    assert np.all(outputs[0.5][2:18, 2:18] == 1)
    assert np.all(outputs[0.35][2:18, 2:18] == 2)
    assert np.all(outputs[0.35][:2] == 0)


def test_evaluation_cache_rejects_training_partition_before_touching_sources(tmp_path):
    # A real manifest is required before any preparation; rejection of invalid
    # partitions is exercised through a minimal valid frozen manifest.
    from liver_tumor.utils import json_write, object_hash
    cases = [{"id": str(i), "voxel_sha256": str(i)} for i in range(3)]
    manifest = {"cases": cases, "splits": {"train": ["0"], "validation": ["1"], "test": ["2"]}}
    manifest["identity"] = object_hash(manifest)
    path = tmp_path / "frozen.json"
    json_write(path, manifest)
    with pytest.raises(ValueError, match="validation/test"):
        prepare_evaluation_cache(path, tmp_path / "nonexistent", tmp_path / "out", splits=("train",))
