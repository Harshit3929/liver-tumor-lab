import pytest

from liver_tumor.settings import inference_settings
from liver_tumor.utils import json_write, sha256_file


def test_settings_follow_the_checkpoint_and_can_be_explicitly_overridden(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"example identity")
    json_write(tmp_path / "inference_config.json", {"checkpoint_sha256": sha256_file(checkpoint),
        "tumor_threshold": 0.35, "tta": True, "min_tumor_mm3": 0})
    settings = inference_settings(checkpoint)
    assert settings["tumor_threshold"] == 0.35 and settings["tta"] is True
    explicit = inference_settings(checkpoint, tumor_threshold=0.5, tta=False)
    assert explicit["tumor_threshold"] == 0.5 and explicit["tta"] is False


def test_settings_for_different_weights_are_rejected(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"current weights")
    json_write(tmp_path / "inference_config.json", {"checkpoint_sha256": "incorrect", "tumor_threshold": 0.5, "tta": False})
    with pytest.raises(ValueError, match="different model weights"):
        inference_settings(checkpoint)


def test_seed_confidence_travels_with_weights_and_invalid_override_is_rejected(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"v2 weights")
    json_write(tmp_path / "inference_config.json", {"checkpoint_sha256": sha256_file(checkpoint),
        "tumor_threshold": .5, "component_seed_threshold": .8, "tta": False})
    assert inference_settings(checkpoint)["component_seed_threshold"] == .8
    with pytest.raises(ValueError, match="component seed threshold"):
        inference_settings(checkpoint, tumor_threshold=.9)
