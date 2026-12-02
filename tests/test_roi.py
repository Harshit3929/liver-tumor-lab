from pathlib import Path

import numpy as np
import pytest
import torch

from liver_tumor.roi import (region_box, largest_liver, encode_roi, tumor_instances,
    compose_prediction, roi_prediction, detection_score, ROISliceDataset)


def test_roi_margin_is_physical_and_does_not_include_distant_component():
    mask = np.zeros((40, 40, 30), bool)
    mask[12:22, 14:25, 10:16] = True
    mask[0, 0, 0] = True
    mask[16:18, 18:20, 12:14] = False  # Enclosed hole must not block tumor refinement.
    liver = largest_liver(mask)
    assert not liver[0, 0, 0]
    assert liver[16:18, 18:20, 12:14].all()
    assert region_box(liver, (1, 2, 5), margin_mm=5) == [7, 27, 11, 28, 9, 17]


def test_roi_encode_preserves_z_offset_and_native_instance_size():
    ct = np.full((40, 40, 20), 80, np.float32)
    label = np.zeros(ct.shape, np.uint8)
    label[10:30, 12:28, 5:15] = 1
    label[18:21, 18:21, 9:11] = 2
    box = [10, 30, 12, 28, 5, 15]
    x, y = encode_roi(ct, 64, box, label)
    assert x.shape == (10, 64, 64) and y.shape == x.shape
    assert np.any(y[4] == 2) and not np.any(y[:4] == 2)
    instances = tumor_instances(label, box, (1, 1, 2), 64)
    assert len(instances) == 1
    assert instances[0]["diameter_mm"] == 4
    assert (instances[0]["z_min"], instances[0]["z_max"]) == (4, 6)


def test_fine_prediction_maps_to_original_grid_and_obeys_predicted_gate():
    class Tumor(torch.nn.Module):
        def forward(self, x):
            logits = torch.zeros(x.shape[0], 3, *x.shape[-2:])
            logits[:, 2] = 10
            return logits
    coarse = np.zeros((30, 32, 20), np.uint8)
    coarse[9:20, 10:23, 7:14] = 1
    box = [7, 23, 8, 26, 5, 16]
    gate = np.zeros((16, 18, 11), bool)
    gate[4:6, 5:7, 3:5] = True
    x = np.zeros((11, 32, 32), np.float16)
    pred = roi_prediction(Tumor(), x, {"roi_box": box, "spacing": [1, 1, 2]}, coarse, gate,
                          torch.device("cpu"), batch_size=3)
    assert pred.shape == coarse.shape
    assert np.count_nonzero(pred == 2) == 8
    assert np.all(pred[11:13, 13:15, 8:10] == 2)
    assert pred[9, 10, 7] == 1
    assert not pred[:7].any()


def test_empty_coarse_fallback_can_restore_fine_liver():
    coarse = np.zeros((8, 8, 8), np.uint8)
    fine = np.ones((4, 4, 4), np.uint8)
    fine[1:3, 1:3, 1:3] = 2
    pred = compose_prediction(coarse, fine, np.ones_like(fine, bool), [2, 6, 2, 6, 2, 6])
    assert np.count_nonzero(pred > 0) == 64
    assert np.count_nonzero(pred == 2) == 8


def test_selection_rewards_small_lesions_and_penalizes_false_positive_tradeoff():
    def metrics(f1, small):
        return {"tumor_positive_case_dice": {"mean": .7}, "lesion_f1": f1,
                "size_strata": {"lt10mm": {"sensitivity": small}}, "lesion_sensitivity": .6}
    assert detection_score(metrics(.6, .3)) > detection_score(metrics(.6, .1))
    assert detection_score(metrics(.6, .3)) > detection_score(metrics(.3, .3))


def test_instance_balancing_draws_only_train_cases_and_oversamples_small_lesions(tmp_path):
    cases = []
    for i in range(10):
        cid = f"train_{i}"
        directory = tmp_path / cid
        directory.mkdir()
        x = np.full((6, 32, 32), .2 if i == 0 else .8, np.float16)
        y = np.ones((6, 32, 32), np.uint8)
        y[2:4, 12:16, 12:16] = 2
        np.save(directory / "x.npy", x)
        np.save(directory / "y.npy", y)
        cases.append({"id": cid, "roi_prepared": True, "x": f"{cid}/x.npy", "y": f"{cid}/y.npy",
            "spacing": [1, 1, 2], "roi_instances": [{"diameter_mm": 5 if i == 0 else 20,
                "pixel_box": [12, 16, 12, 16], "z_min": 2, "z_max": 4}],
            "negative_liver_slices": [0, 1, 4, 5], "liver_slices": list(range(6))})
    validation = {**cases[0], "id": "validation", "x": "must-not-read.npy"}
    manifest = {"cases": cases + [validation], "splits": {"train": [c["id"] for c in cases]}}
    dataset = ROISliceDataset(manifest, tmp_path, 200, augment=False)
    small_samples = sum(float(dataset[i][0].mean()) < .5 for i in range(200))
    assert small_samples > 60  # far above the 10% small-patient fraction
    torch.testing.assert_close(dataset[23][0], dataset[23][0], rtol=0, atol=0)


def test_v2_validation_refuses_exposed_test_partition_without_reading_files():
    from liver_tumor.roi import evaluate_roi
    with pytest.raises(ValueError, match="development patients only"):
        evaluate_roi(None, {}, Path("not-read"), "test", torch.device("cpu"))
