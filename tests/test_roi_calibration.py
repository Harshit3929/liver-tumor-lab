from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

from liver_tumor.metrics import case_metrics, summarize
from liver_tumor.roi import roi_prediction
from liver_tumor.roi_calibration import (GRID, calibrate_v2, choose_candidate, compose_fields,
    confident_tumor, predict_fields, resolve_v2_input)
from liver_tumor.utils import json_read, json_write, sha256_file


def test_confidence_keeps_tiny_strong_lesion_and_its_weak_connected_border():
    probability = np.zeros((24, 24, 8), np.float32)
    probability[2, 2, 2] = .95  # Single-voxel lesion must not be removed by size.
    probability[3, 3, 3] = .55  # 26-connected border belongs to that strong seed.
    probability[12:20, 12:20, 2:5] = .6  # Larger but entirely weak component.
    organ = gate = np.ones(probability.shape, bool)
    pred = confident_tumor(probability, organ, gate, .5, .9)
    assert pred[2, 2, 2] and pred[3, 3, 3]
    assert pred.sum() == 2
    assert confident_tumor(probability, organ, gate, .5, 0).sum() == 194


def test_seed_outside_predicted_gate_cannot_rescue_weak_component():
    probability = np.zeros((10, 10, 10), np.float32)
    probability[3:6, 3:6, 3:6] = .6
    probability[2, 3, 3] = .99
    gate = np.ones(probability.shape, bool)
    gate[2, 3, 3] = False
    assert not confident_tumor(probability, np.ones_like(gate), gate, .5, .9).any()
    with pytest.raises(ValueError, match="Seed confidence"):
        confident_tumor(probability, gate, gate, .7, .6)


def test_float32_fields_reproduce_original_roi_baseline_exactly(tmp_path):
    class Fixed(torch.nn.Module):
        def forward(self, x):
            values = torch.tensor([.1, .35, .55]).log()
            return values[None, :, None, None].expand(x.shape[0], 3, *x.shape[-2:])
    model = Fixed()
    coarse = np.zeros((35, 38, 12), np.uint8)
    coarse[7:29, 8:32, 3:11] = 1
    box = [5, 31, 6, 34, 2, 12]
    gate = np.ones((26, 28, 10), bool)
    gate[0:2] = False
    x = np.zeros((10, 32, 32), np.float16)
    meta = {"roi_box": box, "spacing": [1, 1, 2]}
    expected = roi_prediction(model, x, meta, coarse, gate, torch.device("cpu"), batch_size=3)
    probability, organ = predict_fields(model, x, meta, torch.device("cpu"), batch_size=3, directory=tmp_path)
    assert probability.dtype == np.float32
    actual = compose_fields(coarse, probability, organ, gate, box, .5, 0)
    np.testing.assert_array_equal(actual, expected)


def test_reference_instance_ids_record_exact_losses_without_changing_default_metrics():
    true = np.ones((20, 20, 12), np.uint8)
    true[2:4, 2:4, 2:4] = 2
    true[12:15, 12:15, 6:8] = 2
    pred = true.copy()
    pred[12:15, 12:15, 6:8] = 1
    ordinary = case_metrics(pred, true, (1, 1, 2))
    detailed = case_metrics(pred, true, (1, 1, 2), lesion_details=True)
    objects = detailed["lesions"].pop("reference_instances")
    assert detailed == ordinary
    assert [o["detected"] for o in objects] == [True, False]
    assert [o["reference_component"] for o in objects] == [1, 2]
    assert all(o["size_stratum"] == "lt10mm" for o in objects)


def selection_fixture():
    summary = {"n_cases": 20, "n_tumor_positive": 18,
        "tumor_positive_case_dice": {"mean": .75}, "lesion_f1": .6,
        "false_positive_lesions_per_patient": 8,
        "size_strata": {"lt10mm": {"total": 6, "detected": 4, "sensitivity": 4/6},
            "10to30mm": {"total": 6, "detected": 6, "sensitivity": 1.0},
            "gt30mm": {"total": 0, "detected": 0, "sensitivity": None}}}
    small = [f"case#{i}" for i in range(4)]
    other = [f"case#{i}" for i in range(10, 16)]
    base = {**GRID[0], "summary": summary, "detected_small_reference_lesions": small,
            "detected_reference_lesions": small + other}
    return base


def test_gains_on_other_lesions_cannot_hide_loss_of_baseline_small_detections():
    base = selection_fixture()
    candidate = deepcopy(base)
    candidate.update(GRID[1])
    candidate["summary"]["false_positive_lesions_per_patient"] = 2
    candidate["summary"]["lesion_f1"] = .7
    candidate["detected_small_reference_lesions"] = ["case#2", "case#3", "case#4", "case#5"]
    candidate["detected_reference_lesions"] = candidate["detected_small_reference_lesions"] + base["detected_reference_lesions"][4:]
    annotated, selected = choose_candidate([base, candidate], base["summary"])
    assert selected["component_seed_threshold"] == 0
    assert annotated[1]["guard"]["checks"]["small_lesion_retention"]
    assert not annotated[1]["guard"]["checks"]["baseline_small_lesion_retention"]
    assert annotated[1]["guard"]["lost_baseline_small_lesions"] == ["case#0", "case#1"]


def test_selection_requires_meaningful_fp_reduction_and_preserves_failed_search():
    base = selection_fixture()
    candidate = deepcopy(base)
    candidate.update(GRID[1])
    candidate["summary"]["false_positive_lesions_per_patient"] = 6.1  # under 25% reduction
    _, selected = choose_candidate([base, candidate], base["summary"])
    assert selected["component_seed_threshold"] == 0
    candidate["summary"]["false_positive_lesions_per_patient"] = 4
    _, selected = choose_candidate([base, candidate], base["summary"])
    assert selected["component_seed_threshold"] == .8
    assert selected["guard"]["passes"] and selected["guard"]["target_fp_achieved"]


def test_calibration_refuses_test_before_reading_any_files(tmp_path):
    with pytest.raises(ValueError, match="validation patients only"):
        calibrate_v2("not-read", "not-read", tmp_path, tmp_path, split="test")


def test_full_v2_zip_resolves_but_compact_bundle_is_refused(tmp_path):
    archive = tmp_path / "results_of_v2.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("best.pt", "stage1.pt", "frozen_roi_manifest.json", "best_validation.json"):
            z.writestr("liver_roi_v2/" + name, b"fixture")
        z.writestr("liver_roi_v2/coarse_validation/liver_0.npz", b"coarse")
        z.writestr("liver_roi_v2/validation_best/cases/liver_0.json", b"case")
        z.writestr("liver_roi_v2/latest.pt", b"must not extract")
    root = resolve_v2_input(archive, extraction_root=tmp_path / "scratch")
    assert (root / "coarse_validation/liver_0.npz").is_file()
    assert not (root / "latest.pt").exists()
    compact = tmp_path / "compact.zip"
    with zipfile.ZipFile(compact, "w") as z:
        z.writestr("liver_roi_v2/best.pt", b"fixture")
        z.writestr("liver_roi_v2/frozen_roi_manifest.json", b"fixture")
    with pytest.raises(ValueError, match="complete results_of_v2"):
        resolve_v2_input(compact, extraction_root=tmp_path / "scratch")


def test_complete_calibration_control_flow_exports_consistent_selected_masks(tmp_path, monkeypatch):
    """Synthetic control-plane integration; the scores do not estimate real accuracy."""
    import liver_tumor.roi_calibration as module
    run, cache, output = (tmp_path / n for n in ("run", "cache", "output"))
    run.mkdir()
    (run / "best.pt").write_bytes(b"fake model for control-plane check")
    (run / "stage1.pt").write_bytes(b"fake locator for control-plane check")
    true = np.ones((20, 20, 8), np.uint8)
    true[2:4, 2:4, 2:4] = 2
    true[12:15, 12:15, 2:5] = 2
    probability = np.zeros(true.shape, np.float32)
    probability[true == 2] = .95
    probability[2:4, 12:14, 2:4] = .55  # Weak false alarm to remove.
    organ = gate = np.ones(true.shape, bool)
    coarse = np.ones(true.shape, np.uint8)
    coarse_path = run / "coarse_validation/val.npz"
    coarse_path.parent.mkdir()
    np.savez_compressed(coarse_path, mask=coarse)
    case = {"id": "val", "shape": list(true.shape), "spacing": [1, 1, 1],
            "roi_box": [0, 20, 0, 20, 0, 8], "coarse_sha256": sha256_file(coarse_path)}
    manifest = {"identity": "synthetic", "cases": [case], "splits": {"validation": ["val"], "train": [], "test": []}}
    pred = compose_fields(coarse, probability, organ, gate, case["roi_box"])
    row = {"id": "val", **case_metrics(pred, true, [1, 1, 1])}
    baseline = summarize([row])
    json_write(run / "validation_best/cases/val.json", row)
    monkeypatch.setattr(module, "validate_run", lambda _: (manifest, baseline))
    monkeypatch.setattr(module, "load_checkpoint", lambda *_: (None,
        {"pipeline_metadata": {"pipeline": "liver_roi_v2", "implementation_identity": "synthetic"},
         "manifest_identity": "synthetic", "training_config": {"context_mm": 2.5}}, torch.device("cpu")))
    volume = SimpleNamespace(image=np.zeros(true.shape, np.float32), spacing=np.ones(3), affine=np.eye(4))
    monkeypatch.setattr(module, "checked_volume", lambda *_: (volume, true.copy()))
    def fields(*args):
        directory = Path(args[5])
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in (("tumor_probability.npy", probability), ("fine_organ.npy", organ), ("gate.npy", gate)):
            np.save(directory / name, value)
        json_write(directory / "complete.json", {"sha256": {n: sha256_file(directory / n)
            for n in ("tumor_probability.npy", "fine_organ.npy", "gate.npy")}})
        return probability, organ, gate
    monkeypatch.setattr(module, "cache_fields", fields)
    def save_stub(_mask, _volume, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(b"synthetic export stub")
    monkeypatch.setattr(module, "save_mask", save_stub)
    monkeypatch.setattr(module, "write_diagnostic", lambda _ct, _true, pred, _spacing, path: save_stub(pred, volume, path))
    selection = calibrate_v2(run, "unused", output, cache, device="cpu")
    assert selection["passes_fp_reduction_gate"]
    assert selection["selected"]["component_seed_threshold"] == .8
    assert json_read(output / "progress.json")["status"] == "completed"
    assert json_read(output / "model/inference_config.json")["component_seed_threshold"] == .8
    exported = json_read(output / "selected/cases/val.json")
    assert exported["lesions"]["false_positives"] == 0
    assert exported["lesions"]["matched"] == 2
    assert (output / "selected/predictions/val.nii.gz").is_file()
    # Recreate lost scratch fields even if completed per-case reports survived.
    (cache / "val/tumor_probability.npy").unlink()
    resumed = calibrate_v2(run, "unused", output, cache, device="cpu")
    assert resumed["selected"] == selection["selected"]
