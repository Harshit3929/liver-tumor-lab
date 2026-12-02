from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from .data import open_manifest, source_paths
from .metrics import CONNECTIVITY, case_metrics, summarize, volumetry
from .model import SegmentationModel
from .utils import json_read, json_write, object_hash, sha256_file
from .volume import encode_volume, load_label, load_volume, save_mask


class TimeBudgetExceeded(RuntimeError):
    pass


def device_for(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation cannot see a GPU")
    return torch.device(name)


def load_checkpoint(path, device="auto"):
    device = device_for(device)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    model = SegmentationModel(**state["model_config"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, state, device


@torch.inference_mode()
def probability_batches(model, x, meta, device, batch_size=8, context_mm=2.5, tta=False,
                        deadline=None, progress=None):
    model.eval()
    shape = tuple(meta["shape"])
    crop = meta["crop"]
    x0, x1, y0, y1 = crop
    if x.shape[0] != shape[2] or not (0 <= x0 < x1 <= shape[0] and 0 <= y0 < y1 <= shape[1]):
        raise ValueError("Invalid cached depth/crop metadata")
    step = max(1, int(round(context_mm / meta["spacing"][2])))
    for start in range(0, len(x), batch_size):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeBudgetExceeded("Stopped at wall-clock deadline")
        zs = np.arange(start, min(start + batch_size, len(x)))
        indices = np.clip(zs[:, None] + np.arange(-2, 3)[None, :] * step, 0, len(x) - 1)
        batch = torch.from_numpy(np.array(x[indices], dtype=np.float32)).to(device)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probs = model(batch).float().softmax(1)
            if tta:
                mirror = model(batch.flip(-1)).float().softmax(1).flip(-1)
                probs = (probs + mirror) / 2
        # Interpolate probabilities, not hard labels, back to the original physical grid.
        probs = F.interpolate(probs.cpu(), size=(x1 - x0, y1 - y0), mode="bilinear", align_corners=False)
        yield zs, probs[:, 1:].sum(1).numpy(), probs[:, 2].numpy()
        if progress:
            progress(float((start + len(zs)) / len(x)))


@torch.inference_mode()
def predict_thresholds(model, x, meta, device, thresholds=(0.5,), batch_size=8,
                       context_mm=2.5, tta=False, deadline=None, progress=None):
    thresholds = tuple(thresholds)
    if not thresholds or any(not 0 < t < 1 for t in thresholds):
        raise ValueError("Tumor thresholds must be strictly between 0 and 1")
    predictions = {t: np.zeros(tuple(meta["shape"]), dtype=np.uint8) for t in thresholds}
    x0, x1, y0, y1 = meta["crop"]
    for zs, liver_prob, tumor_prob in probability_batches(model, x, meta, device, batch_size,
            context_mm, tta, deadline, progress):
        liver = liver_prob >= 0.5
        for threshold, pred in predictions.items():
            labels = liver.astype(np.uint8)
            labels[(tumor_prob >= threshold) & liver] = 2
            pred[x0:x1, y0:y1, zs] = np.moveaxis(labels, 0, -1)
    return predictions


@torch.inference_mode()
def predict_encoded(model, x, meta, device, batch_size=8, tumor_threshold=0.5, context_mm=2.5,
                    tta=False, min_tumor_mm3=0.0, deadline=None, progress=None):
    pred = predict_thresholds(model, x, meta, device, (tumor_threshold,), batch_size,
        context_mm, tta, deadline, progress)[tumor_threshold]
    if min_tumor_mm3 > 0:
        components, count = ndimage.label(pred == 2, CONNECTIVITY)
        volumes = np.bincount(components.ravel(), minlength=count + 1) * abs(np.linalg.det(np.array(meta["affine"])[:3, :3]))
        small = volumes < min_tumor_mm3
        small[0] = False
        pred[small[components]] = 1
    return pred


def evaluate_model(model, manifest, root, split, device, batch_size=8, tumor_threshold=0.5,
                   context_mm=2.5, tta=False, min_tumor_mm3=0, surfaces=False, output=None,
                   deadline=None, save_predictions=False, source_root=None):
    rows = []
    selected = set(manifest["splits"][split])
    for case in manifest["cases"]:
        if case["id"] not in selected:
            continue
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeBudgetExceeded("Validation did not finish before the deadline; partial results are not used for model selection")
        started = time.monotonic()
        x = np.load(Path(root) / case["x"], mmap_mode="r")
        image_path, label_path = source_paths(case, source_root)
        if source_root is not None:
            for path, key in ((image_path, "image"), (label_path, "label")):
                if sha256_file(path) != case[key + "_sha256"]:
                    raise ValueError(f"Source file changed: {case['id']} {key}")
        volume = load_volume(image_path)
        if list(volume.image.shape) != case["shape"] or not np.allclose(volume.affine, case["affine"], atol=1e-3):
            raise ValueError(f"Source geometry changed: {case['id']}")
        true = load_label(label_path, volume)
        pred = predict_encoded(model, x, case, device, batch_size, tumor_threshold, context_mm,
                               tta, min_tumor_mm3, deadline=deadline)
        row = {"id": case["id"], **case_metrics(pred, true, case["spacing"], surfaces),
               "runtime_seconds": time.monotonic() - started}
        rows.append(row)
        print(f"{split}: {case['id']} liver={row['liver']['dice']} tumor={row['tumor']['dice']}", flush=True)
        if output:
            out = Path(output)
            json_write(out / "cases" / f"{case['id']}.json", row)
            if save_predictions:
                save_mask(pred, volume, out / "predictions" / f"{case['id']}.nii.gz")
    summary = summarize(rows)
    if output:
        out = Path(output)
        json_write(out / "summary.json", summary)
        with (out / "case_metrics.csv").open("w", newline="", encoding="utf-8") as f:
            fields = ["id", "liver_dice", "tumor_dice", "tumor_precision", "tumor_recall", "true_lesions", "matched_lesions", "false_positive_lesions", "runtime_seconds"]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({"id": row["id"], "liver_dice": row["liver"]["dice"], "tumor_dice": row["tumor"]["dice"],
                    "tumor_precision": row["tumor"]["precision"], "tumor_recall": row["tumor"]["recall"],
                    "true_lesions": row["lesions"]["true_lesions"], "matched_lesions": row["lesions"]["matched"],
                    "false_positive_lesions": row["lesions"]["false_positives"], "runtime_seconds": row["runtime_seconds"]})
    return summary


def evaluate(checkpoint, manifest_path, output, split="validation", device="auto", batch_size=8,
             tumor_threshold=0.5, tta=False, min_tumor_mm3=0, surfaces=False, final_test=False,
             save_predictions=False, source_root=None):
    if split == "train":
        raise ValueError("Training patients cannot be used by the evaluation command")
    if split == "test" and not final_test:
        raise ValueError("Test remains sealed. Explicitly select --final-test only after freezing the model/configuration.")
    manifest, root = open_manifest(manifest_path)
    model, state, dev = load_checkpoint(checkpoint, device)
    if state.get("pipeline_metadata", {}).get("pipeline") == "liver_roi_v2":
        raise ValueError("Use the ROI development evaluator for V2; the V1 evaluator does not implement its preprocessing")
    if state["manifest_identity"] != manifest["identity"]:
        raise ValueError("Checkpoint and dataset/splits do not match")
    protocol = {"checkpoint_sha256": sha256_file(checkpoint), "manifest_identity": manifest["identity"],
                "split": split, "tumor_threshold": tumor_threshold, "tta": tta, "min_tumor_mm3": min_tumor_mm3,
                "context_mm": state["training_config"]["context_mm"], "surfaces": surfaces}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    lock = Path(checkpoint).resolve().parent / "final_test_lock.json"
    if split == "test":
        if lock.exists() and json_read(lock) != protocol:
            raise ValueError("Final test was already opened for a different model/configuration. Report it as a new exploratory experiment instead.")
        json_write(lock, protocol)
    json_write(output / "protocol.json", protocol)
    summary = evaluate_model(model, manifest, root, split, dev, batch_size, tumor_threshold,
        state["training_config"]["context_mm"], tta, min_tumor_mm3, surfaces, output,
        save_predictions=save_predictions, source_root=source_root)
    return summary


def predict_file(checkpoint, image, output, device="auto", batch_size=8, tumor_threshold=None,
                 tta=None, progress=None):
    started = time.monotonic()
    from .settings import inference_settings
    settings = inference_settings(checkpoint, tumor_threshold, tta)
    model, state, dev = load_checkpoint(checkpoint, device)
    if state.get("pipeline_metadata", {}).get("pipeline") == "liver_roi_v2":
        from .roi import predict_roi_file
        return predict_roi_file(checkpoint, image, output, model, state, dev, settings, batch_size, progress)
    if settings.get("component_seed_threshold", 0):
        raise ValueError("Component confidence calibration is supported only by the V2 liver-ROI pipeline")
    volume = load_volume(image)
    x, _, crop = encode_volume(volume.image, state["size"])
    meta = {"shape": list(volume.image.shape), "crop": crop, "spacing": volume.spacing.tolist(), "affine": volume.affine.tolist()}
    pred = predict_encoded(model, x, meta, dev, batch_size, settings["tumor_threshold"],
                           state["training_config"]["context_mm"], settings["tta"],
                           min_tumor_mm3=settings["min_tumor_mm3"], progress=progress)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_mask(pred, volume, output / "segmentation.nii.gz")
    report = {"model_sha256": settings["checkpoint_sha256"], "training_step": state["step"],
              "tumor_threshold": settings["tumor_threshold"], "tta": settings["tta"],
              "min_tumor_mm3": settings["min_tumor_mm3"], "configuration_source": settings["configuration_source"], "spatial_units": "mm",
              "runtime_seconds": time.monotonic() - started, **volumetry(pred, volume.affine),
              "status": "Model prediction for research; measured quality is in the evaluation report"}
    json_write(output / "measurements.json", report)
    return pred, volume, report
