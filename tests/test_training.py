import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from liver_tumor.data import SliceDataset, _stratified_ids, validate_manifest
from liver_tumor.inference import predict_encoded
from liver_tumor.model import SegmentationLoss, SegmentationModel
from liver_tumor.smoke import smoke
from liver_tumor.train import atomic_checkpoint, restore_rng, rng_state
from liver_tumor.utils import object_hash

torch.set_num_threads(2)


def fake_manifest():
    cases = [{"id": f"case_{i:03d}", "tumor_voxels": 0 if i % 5 == 0 else 100 * i,
              "voxel_sha256": str(i)} for i in range(131)]
    m = {"cases": cases, "splits": _stratified_ids(cases)}
    m["identity"] = object_hash(m)
    return m


def test_fixed_split_is_disjoint_and_has_expected_counts():
    manifest = fake_manifest()
    validate_manifest(manifest)
    assert {k: len(v) for k, v in manifest["splits"].items()} == {"train": 90, "validation": 20, "test": 21}
    assert manifest["splits"] == _stratified_ids(list(reversed(manifest["cases"])))


def test_patient_overlap_and_duplicate_content_rejected():
    manifest = fake_manifest()
    manifest["splits"]["test"][0] = manifest["splits"]["train"][0]
    with pytest.raises(ValueError, match="leakage"):
        validate_manifest(manifest)
    manifest = fake_manifest()
    manifest["cases"][1]["voxel_sha256"] = manifest["cases"][0]["voxel_sha256"]
    with pytest.raises(ValueError, match="Duplicate image"):
        validate_manifest(manifest)


def test_synthetic_tiny_set_learns_and_checkpoint_restores(tmp_path):
    result = smoke(tmp_path, steps=25)
    assert result["last_loss"] < result["first_loss"] * 0.8


def test_optimizer_and_rng_resume_exact_next_update(tmp_path):
    torch.manual_seed(7)
    np.random.seed(7)
    model = SegmentationModel(base=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    lossfn = SegmentationLoss()
    x, y = torch.rand(2, 5, 32, 32), torch.randint(0, 3, (2, 32, 32))
    def update(m, o):
        o.zero_grad()
        loss = lossfn(m(x), y)
        loss.backward()
        o.step()
    update(model, opt)
    atomic_checkpoint(tmp_path / "resume.pt", {"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": rng_state()})
    update(model, opt)
    expected = copy.deepcopy(model.state_dict())
    state = torch.load(tmp_path / "resume.pt", weights_only=True)
    resumed = SegmentationModel(base=8)
    optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3)
    resumed.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    update(resumed, optimizer)
    for key in expected:
        torch.testing.assert_close(expected[key], resumed.state_dict()[key], rtol=0, atol=0)


def test_inference_restores_crop_and_does_not_use_test_labels():
    class AlwaysTumor(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(x.shape[0], 3, *x.shape[-2:])
            out[:, 2] = 12
            return out
    x = np.zeros((3, 16, 16), np.float16)
    meta = {"shape": [20, 24, 3], "crop": [2, 18, 4, 20], "spacing": [1, 1, 2], "affine": np.diag([1, 1, 2, 1]).tolist()}
    pred = predict_encoded(AlwaysTumor(), x, meta, torch.device("cpu"), batch_size=2)
    assert pred.shape == (20, 24, 3)
    assert np.all(pred[2:18, 4:20] == 2)
    assert np.count_nonzero(pred) == 16 * 16 * 3


def test_sampler_only_draws_train_patients_and_is_reproducible(tmp_path):
    x = np.full((6, 32, 32), 0.5, np.float16)
    y = np.ones((6, 32, 32), np.uint8)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "y.npy", y)
    case = {"id": "train", "x": "x.npy", "y": "y.npy", "spacing": [1, 1, 1], "tumor_slices": [], "liver_slices": list(range(6))}
    # Validation references deliberately don't exist: any leakage will fail.
    validation = {**case, "id": "validation", "x": "missing.npy"}
    dataset = SliceDataset({"cases": [case, validation], "splits": {"train": ["train"]}}, tmp_path, 10)
    a, b = dataset[3], dataset[3]
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    assert a[0].shape == (5, 32, 32)
