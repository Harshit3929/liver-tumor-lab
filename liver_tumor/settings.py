"""Inference settings travel with the weights so the demo matches the test protocol."""
from pathlib import Path

from .utils import json_read, sha256_file


def inference_settings(checkpoint, tumor_threshold=None, tta=None):
    path = Path(checkpoint).with_name("inference_config.json")
    saved = json_read(path) if path.is_file() else {}
    digest = sha256_file(checkpoint)
    if saved and saved.get("checkpoint_sha256") != digest:
        raise ValueError("Inference configuration belongs to different model weights")
    threshold = saved.get("tumor_threshold", 0.5) if tumor_threshold is None else tumor_threshold
    use_tta = saved.get("tta", False) if tta is None else tta
    minimum = saved.get("min_tumor_mm3", 0)
    seed = saved.get("component_seed_threshold", 0)
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError("Invalid inference tumor threshold")
    if not isinstance(use_tta, bool) or not isinstance(minimum, (int, float)) or minimum < 0:
        raise ValueError("Invalid inference TTA or component filtering setting")
    if (isinstance(seed, bool) or not isinstance(seed, (int, float))
            or not (seed == 0 or threshold <= seed < 1)):
        raise ValueError("Invalid component seed threshold: use zero or a confidence at least the tumor threshold and below one")
    return {"checkpoint_sha256": digest, "tumor_threshold": float(threshold), "tta": use_tta,
            "min_tumor_mm3": minimum, "component_seed_threshold": float(seed),
            "configuration_source": str(path) if saved else "defaults"}
