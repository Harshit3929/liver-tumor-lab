"""A fixed, small validation search followed by a frozen configuration.

Never reads test patients. Does not retrain or modify model weights.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .data import open_manifest, source_paths
from .inference import load_checkpoint, predict_thresholds
from .metrics import case_metrics, summarize
from .utils import json_read, json_write, object_hash, sha256_file
from .volume import load_label, load_volume


def calibrate(checkpoint, manifest_path, output, source_root=None, device="auto", batch_size=8,
              thresholds=(0.5, 0.35), tta_modes=(False, True)):
    manifest, cache_root = open_manifest(manifest_path)
    model, state, dev = load_checkpoint(checkpoint, device)
    if state["manifest_identity"] != manifest["identity"]:
        raise ValueError("Checkpoint does not match the frozen patient split")
    thresholds = tuple(float(t) for t in thresholds)
    if not thresholds or len(set(thresholds)) != len(thresholds) or any(not 0 < t < 1 for t in thresholds):
        raise ValueError("Use unique thresholds strictly between zero and one")
    tta_modes = tuple(bool(t) for t in tta_modes)
    protocol = {"checkpoint_sha256": sha256_file(checkpoint), "manifest_identity": manifest["identity"],
                "thresholds": list(thresholds), "tta_modes": list(tta_modes),
                "min_tumor_mm3": 0, "selection_score": "positive-case tumor Dice + 0.1 * positive-case liver Dice",
                "split": "validation", "context_mm": state["training_config"]["context_mm"]}
    protocol["implementation_identity"] = object_hash({name: sha256_file(Path(__file__).with_name(name))
        for name in ("calibration.py", "inference.py", "model.py", "metrics.py", "volume.py")})
    identity = object_hash(protocol)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    chosen_file = output / "selection.json"
    if chosen_file.exists():
        chosen = json_read(chosen_file)
        if chosen["calibration_identity"] != identity:
            raise ValueError("Existing selection belongs to a different calibration experiment")
        return chosen
    if (Path(checkpoint).parent / "final_test_lock.json").exists():
        raise ValueError("Final test has already been opened; do not tune against a previously tested experiment")
    json_write(output / "protocol.json", protocol)
    rows = {(tta, threshold): [] for tta in tta_modes for threshold in thresholds}
    val_ids = set(manifest["splits"]["validation"])
    for case in manifest["cases"]:
        if case["id"] not in val_ids:
            continue
        image_path, label_path = source_paths(case, source_root)
        for path, key in ((image_path, "image"), (label_path, "label")):
            if sha256_file(path) != case[key + "_sha256"]:
                raise ValueError(f"Source differs from original run: {case['id']} {key}")
        volume = load_volume(image_path)
        if list(volume.image.shape) != case["shape"] or not np.allclose(volume.affine, case["affine"], atol=1e-3):
            raise ValueError(f"Source geometry differs from original run: {case['id']}")
        true = load_label(label_path, volume)
        x = np.load(cache_root / case["x"], mmap_mode="r")
        for tta in tta_modes:
            started = time.monotonic()
            predictions = predict_thresholds(model, x, case, dev, thresholds, batch_size,
                state["training_config"]["context_mm"], tta)
            for threshold, pred in predictions.items():
                row = {"id": case["id"], **case_metrics(pred, true, case["spacing"]),
                       "shared_inference_seconds": time.monotonic() - started}
                rows[tta, threshold].append(row)
                variant = f"tta{int(tta)}_threshold{threshold:.2f}"
                json_write(output / variant / "cases" / (case["id"] + ".json"), row)
                print(f"Validation {case['id']} {variant}: tumor Dice={row['tumor']['dice']}", flush=True)
            del predictions
    candidates = []
    for (tta, threshold), cases in rows.items():
        if len(cases) != len(val_ids):
            raise ValueError("Incomplete validation cohort; selection refused")
        summary = summarize(cases)
        tumor = summary["tumor_positive_case_dice"]["mean"]
        liver = summary["liver_positive_case_dice"]["mean"]
        if tumor is None or liver is None:
            raise ValueError("Validation cohort lacks labeled positive liver/tumor cases")
        candidate = {"tta": tta, "tumor_threshold": threshold, "min_tumor_mm3": 0,
                     "score": tumor + 0.1 * liver, "summary": summary}
        candidates.append(candidate)
        json_write(output / f"tta{int(tta)}_threshold{threshold:.2f}" / "summary.json", summary)
    # Keep the first candidate for exact score ties: plain 0.5 precedes added complexity.
    chosen = max(candidates, key=lambda c: c["score"])
    selection = {"calibration_identity": identity, "protocol": protocol, "selected": chosen,
                 "candidates": candidates, "selection_bias_note": "Validation was used to choose this configuration; final test remains the independent internal estimate."}
    json_write(chosen_file, selection)
    return selection
