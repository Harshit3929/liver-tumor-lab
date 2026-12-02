import numpy as np
import pytest
import torch

from liver_tumor.model import SegmentationModel
from liver_tumor.roi import ROISliceDataset, detection_score
from liver_tumor.train import train
from liver_tumor.utils import json_write, object_hash, sha256_file


def test_warm_start_preserves_pipeline_and_best_case_reports(tmp_path):
    """Control-plane integration only; synthetic scores do not measure model quality."""
    torch.set_num_threads(2)
    cache = tmp_path / "cache"
    cache.mkdir()
    x = np.full((6, 32, 32), .5, np.float16)
    y = np.ones((6, 32, 32), np.uint8)
    y[2:4, 12:16, 12:16] = 2
    np.save(cache / "x.npy", x)
    np.save(cache / "y.npy", y)
    base = {"roi_prepared": True, "x": "x.npy", "y": "y.npy", "spacing": [1, 1, 1],
        "roi_instances": [{"diameter_mm": 4, "pixel_box": [12, 16, 12, 16], "z_min": 2, "z_max": 4}],
        "negative_liver_slices": [0, 1, 4, 5], "liver_slices": list(range(6))}
    cases = [{**base, "id": name, "voxel_sha256": name} for name in ("train", "validation", "test")]
    cases[-1]["x"] = "must-not-open-test.npy"
    manifest = {"cases": cases, "splits": {"train": ["train"], "validation": ["validation"], "test": ["test"]},
                "size": 32, "seed": 42}
    manifest["identity"] = object_hash(manifest)
    manifest_path = cache / "manifest.json"
    json_write(manifest_path, manifest)
    torch.manual_seed(777)
    initial_model = SegmentationModel(base=8)
    initial = tmp_path / "initial.pt"
    torch.save({"model": initial_model.state_dict(), "step": 8800}, initial)
    score = {"liver_positive_case_dice": {"mean": .95}, "tumor_positive_case_dice": {"mean": .6},
             "lesion_f1": .5, "lesion_sensitivity": .5, "size_strata": {"lt10mm": {"sensitivity": .25}}}
    def evaluator(*args, output=None, **kwargs):
        json_write(output / "summary.json", score)
        json_write(output / "cases" / "validation.json", {"id": "validation", "synthetic_control_test": True})
        return score
    output = tmp_path / "run"
    pipeline = {"pipeline": "liver_roi_v2", "purpose": "synthetic control-plane check"}
    train(manifest_path, output, encoder="compact", pretrained=False, base=8,
          epochs=1, steps_per_epoch=2, batch_size=2, lr=0, workers=0, device="cpu", max_hours=.1,
          initial_checkpoint=initial, pipeline_metadata=pipeline, dataset_factory=ROISliceDataset,
          validation_fn=evaluator, score_fn=detection_score)
    state = torch.load(output / "best.pt", weights_only=True)
    assert state["pipeline_metadata"] == pipeline
    assert state["training_config"]["initial_checkpoint_sha256"] == sha256_file(initial)
    assert state["step"] == 2
    assert (output / "validation_best/cases/validation.json").is_file()
    for key, value in initial_model.state_dict().items():
        torch.testing.assert_close(state["model"][key], value, rtol=0, atol=0)
    from liver_tumor.inference import evaluate
    with pytest.raises(ValueError, match="V1 evaluator"):
        evaluate(output / "best.pt", manifest_path, tmp_path / "wrong_pipeline")
