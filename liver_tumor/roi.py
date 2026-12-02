"""V2: liver-ROI fine-tuning. V1 artifacts and the original split remain unchanged."""
from __future__ import annotations

from pathlib import Path
import os
import shutil

import numpy as np
from scipy import ndimage

from .data import open_manifest, source_paths
from .inference import load_checkpoint, predict_encoded, TimeBudgetExceeded
from .metrics import CONNECTIVITY, case_metrics, summarize
from .utils import json_read, json_write, object_hash, sha256_file
from .volume import load_label, load_volume, resize_plane, WINDOW, body_crop

PIPELINE = "liver_roi_v2"


def region_box(mask, spacing, margin_mm=20):
    if not np.any(mask):
        return None
    bounds = []
    for axis in range(3):
        remaining = tuple(i for i in range(3) if i != axis)
        occupied = np.flatnonzero(np.any(mask, axis=remaining))
        pad = int(np.ceil(margin_mm / spacing[axis]))
        bounds.extend([max(0, int(occupied[0]) - pad), min(mask.shape[axis], int(occupied[-1]) + 1 + pad)])
    return bounds


def largest_liver(mask):
    labels, n = ndimage.label(mask, CONNECTIVITY)
    if not n:
        return np.zeros(mask.shape, bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(sizes.argmax()))


def roi_slices(box):
    return tuple(slice(box[i], box[i + 1]) for i in (0, 2, 4))


def encode_roi(image, size, box, label=None):
    x0, x1, y0, y1, z0, z1 = box
    x = np.empty((z1 - z0, size, size), dtype=np.float16)
    y = None if label is None else np.empty(x.shape, dtype=np.uint8)
    for i, z in enumerate(range(z0, z1)):
        plane = np.clip((image[x0:x1, y0:y1, z] - WINDOW[0]) / (WINDOW[1] - WINDOW[0]), 0, 1)
        x[i] = resize_plane(plane, (size, size))
        if y is not None:
            y[i] = resize_plane(label[x0:x1, y0:y1, z], (size, size), order=0)
    return x, y


def tumor_instances(label, box, spacing, size):
    """Instance sizes come from native labels, before in-plane resizing."""
    foreground = label[roi_slices(box)] == 2
    components, _ = ndimage.label(foreground, CONNECTIVITY)
    result = []
    scale_x, scale_y = size / foreground.shape[0], size / foreground.shape[1]
    for slices in ndimage.find_objects(components):
        diameter = max((s.stop - s.start) * step for s, step in zip(slices, spacing))
        sx, sy, sz = slices
        pixel_box = [max(0, int(np.floor(sx.start * scale_x))), min(size, int(np.ceil(sx.stop * scale_x))),
                     max(0, int(np.floor(sy.start * scale_y))), min(size, int(np.ceil(sy.stop * scale_y)))]
        result.append({"diameter_mm": float(diameter), "pixel_box": pixel_box,
                       "z_min": sz.start, "z_max": sz.stop})
    return result


def gate_roi(coarse, box, spacing, margin_mm=5):
    selected = largest_liver(coarse > 0)[roi_slices(box)]
    if not selected.any():
        # Input-derived failure fallback, never reference-mask dependent.
        return np.ones(selected.shape, dtype=bool), "empty_coarse_liver_fallback"
    distance = ndimage.distance_transform_edt(~selected, sampling=spacing)
    return distance <= margin_mm, "predicted_liver_gate"


def compose_prediction(coarse, fine_roi, gate, box):
    expected = tuple(box[i + 1] - box[i] for i in (0, 2, 4))
    if fine_roi.shape != expected or gate.shape != expected:
        raise ValueError("ROI geometry mismatch")
    result = (coarse > 0).astype(np.uint8)
    view = result[roi_slices(box)]
    if not np.any(coarse):
        view[fine_roi > 0] = 1
    view[(fine_roi == 2) & gate] = 2
    return result


def roi_prediction(model, x, meta, coarse, gate, device, batch_size=4, threshold=0.5,
                   context_mm=2.5, deadline=None, tta=False):
    box = meta["roi_box"]
    local_shape = [box[1] - box[0], box[3] - box[2], box[5] - box[4]]
    local = {"shape": local_shape, "crop": [0, local_shape[0], 0, local_shape[1]], "spacing": meta["spacing"]}
    fine = predict_encoded(model, x, local, device, batch_size, threshold, context_mm, tta=tta, deadline=deadline)
    return compose_prediction(coarse, fine, gate, box)


def detection_score(summary):
    tumor = summary["tumor_positive_case_dice"]["mean"]
    f1 = summary["lesion_f1"]
    small = summary["size_strata"]["lt10mm"]["sensitivity"]
    if tumor is None or f1 is None:
        raise ValueError("Development cohort must contain tumor annotations")
    if small is None:
        small = summary["lesion_sensitivity"] or 0
    return 0.60 * tumor + 0.25 * f1 + 0.15 * small


def prepare_roi(parent_manifest_path, source_root, coarse_checkpoint, output, run_output,
                size=448, margin_mm=20, gate_mm=5, device="cuda", batch_size=8,
                resume_run=None):
    """Only original training/validation patients are read. No test scoring here."""
    from tqdm import tqdm
    parent, _ = open_manifest(parent_manifest_path)
    output, run_output = Path(output).resolve(), Path(run_output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (run_output / "coarse_validation").mkdir(parents=True, exist_ok=True)
    coarse_sha = sha256_file(coarse_checkpoint)
    protocol = {"pipeline": PIPELINE, "parent_identity": parent["identity"], "coarse_sha256": coarse_sha,
                "size": size, "roi_margin_mm": margin_mm, "gate_mm": gate_mm,
                "training_crop": "ground-truth whole liver; augmented during sampling",
                "validation_crop": "predicted whole liver only",
                "sampling": "40% small-instance, 25% any-instance, 25% liver, 10% background",
                "selection": "0.60 tumor Dice + 0.25 lesion F1 + 0.15 small-lesion recall"}
    protocol["coarse_mask_processing"] = "largest 26-connected component and fill enclosed 3D holes"
    if size < 32 or size % 32:
        raise ValueError("ROI size must be a positive multiple of 32")
    saved = None
    if resume_run:
        saved = json_read(Path(resume_run) / "frozen_roi_manifest.json")
        from .data import validate_manifest
        validate_manifest(saved)
        if saved["roi_protocol"] != protocol:
            raise ValueError("Resume preprocessing protocol differs from the saved ROI run")
    elif (output / "manifest.json").exists():
        saved, _ = open_manifest(output / "manifest.json")
        if saved["roi_protocol"] != protocol:
            raise ValueError("ROI cache directory belongs to a different configuration")
    prior = {c["id"]: c for c in saved["cases"]} if saved else {}
    coarse_model = None
    coarse_state = None
    dev = None
    cases = []
    val_ids, train_ids = set(parent["splits"]["validation"]), set(parent["splits"]["train"])
    for original in tqdm(parent["cases"], desc="Prepare liver ROI train/validation"):
        cid = original["id"]
        if cid not in train_ids | val_ids:
            cases.append({**original, "roi_prepared": False})
            continue
        image_path, label_path = source_paths(original, source_root)
        for path, key in ((image_path, "image"), (label_path, "label")):
            if sha256_file(path) != original[key + "_sha256"]:
                raise ValueError(f"Source differs from the frozen V1 dataset: {cid} {key}")
        cached = prior.get(cid)
        if cached is None and (output / cid / "case.json").is_file():
            cached = json_read(output / cid / "case.json")
            if cached.get("roi_protocol_identity") != object_hash(protocol):
                raise ValueError("Per-case ROI cache uses a different protocol; use a new cache directory")
        keys = ("x", "y", "gate", "coarse") if cid in val_ids else ("x", "y")
        if cached and all((output / cached[k]).is_file() and sha256_file(output / cached[k]) == cached[k + "_sha256"] for k in keys):
            if cid in val_ids:
                shutil.copy2(output / cached["coarse"], run_output / "coarse_validation" / f"{cid}.npz")
            cases.append(cached)
            continue
        volume = load_volume(image_path)
        label = load_label(label_path, volume)
        if list(volume.image.shape) != original["shape"] or not np.allclose(volume.affine, original["affine"], atol=1e-3):
            raise ValueError(f"Frozen geometry mismatch: {cid}")
        directory = output / cid
        directory.mkdir(exist_ok=True)
        fallback = cached.get("roi_fallback") if cached else None
        coarse = None
        if cid in train_ids:
            box = cached["roi_box"] if cached else region_box(label > 0, volume.spacing, margin_mm)
            if box is None:
                raise ValueError(f"Training liver annotation is empty: {cid}")
        else:
            previous_coarse = Path(resume_run) / "coarse_validation" / f"{cid}.npz" if resume_run else None
            if cached and previous_coarse and previous_coarse.is_file():
                shutil.copy2(previous_coarse, directory / "coarse.npz")
                if sha256_file(directory / "coarse.npz") != cached["coarse_sha256"]:
                    raise ValueError(f"Saved coarse prediction identity mismatch: {cid}")
                coarse = np.load(directory / "coarse.npz")["mask"]
            else:
                if coarse_model is None:
                    coarse_model, coarse_state, dev = load_checkpoint(coarse_checkpoint, device)
                    if coarse_state["manifest_identity"] != parent["identity"]:
                        raise ValueError("V1 organ locator does not match the frozen patient split")
                from .volume import encode_volume
                body_x, _, body_box = encode_volume(volume.image, coarse_state["size"])
                meta = {"shape": original["shape"], "crop": body_box, "spacing": original["spacing"], "affine": original["affine"]}
                coarse = predict_encoded(coarse_model, body_x, meta, dev, batch_size,
                    tumor_threshold=0.5, context_mm=coarse_state["training_config"]["context_mm"])
                np.savez_compressed(directory / "coarse.npz", mask=coarse)
                del body_x
            major = largest_liver(coarse > 0)
            box = cached["roi_box"] if cached else region_box(major, volume.spacing, margin_mm)
            if box is None:
                a, b, c, d = body_crop(volume.image)
                box = [a, b, c, d, 0, volume.image.shape[2]]
                fallback = "empty_coarse_liver_full_body_crop"
            gate, gate_status = gate_roi(coarse, box, volume.spacing, gate_mm)
            with (directory / "gate.npy").open("wb") as f:
                np.save(f, gate)
            shutil.copy2(directory / "coarse.npz", run_output / "coarse_validation" / f"{cid}.npz")
        estimate = (box[5] - box[4]) * size * size * 3 + 512 * 1024**2
        if shutil.disk_usage(output).free < estimate:
            raise OSError("Insufficient scratch space for higher-resolution ROI cache")
        x, y = encode_roi(volume.image, size, box, label)
        for name, array in (("x", x), ("y", y)):
            temp = directory / f"roi_{name}.npy.part"
            with temp.open("wb") as f:
                np.save(f, array)
            os.replace(temp, directory / f"roi_{name}.npy")
        instances = tumor_instances(label, box, volume.spacing, size)
        case = {**original, "roi_prepared": True, "roi_box": box, "size": size,
                "roi_protocol_identity": object_hash(protocol),
                "x": f"{cid}/roi_x.npy", "y": f"{cid}/roi_y.npy", "roi_instances": instances,
                "tumor_slices": np.flatnonzero(np.any(y == 2, axis=(1, 2))).tolist(),
                "liver_slices": np.flatnonzero(np.any(y > 0, axis=(1, 2))).tolist(),
                "negative_liver_slices": np.flatnonzero(np.any(y == 1, axis=(1, 2)) & ~np.any(y == 2, axis=(1, 2))).tolist()}
        for name in ("x", "y"):
            case[name + "_sha256"] = sha256_file(output / case[name])
        if cid in val_ids:
            case.update({"gate": f"{cid}/gate.npy", "coarse": f"{cid}/coarse.npz", "roi_fallback": fallback,
                         "gate_status": gate_status})
            for name in ("gate", "coarse"):
                case[name + "_sha256"] = sha256_file(output / case[name])
            inside = label[roi_slices(box)] == 2
            case["validation_roi_diagnostic"] = {"true_tumor_voxels": int((label == 2).sum()),
                "inside_box": int(inside.sum()), "inside_gate": int((inside & gate).sum())}
        if cached:
            for name in keys:
                if case[name + "_sha256"] != cached[name + "_sha256"]:
                    raise ValueError(f"Recreated ROI cache differs from saved run: {cid} {name}")
        json_write(directory / "case.json", case)
        cases.append(case)
    manifest = {"version": 2, "preprocess_version": 2, "size": size, "seed": parent["seed"],
                "cases": cases, "splits": parent["splits"], "roi_protocol": protocol,
                "parent_identity": parent["identity"], "normalization": parent["normalization"],
                "protocol": "V2 development only; original test partition is exposed and is not scored by this job"}
    manifest["identity"] = object_hash(manifest)
    from .data import validate_manifest
    validate_manifest(manifest)
    if saved and manifest["identity"] != saved["identity"]:
        raise ValueError("Recreated ROI manifest differs from the original V2 run")
    json_write(output / "manifest.json", manifest)
    json_write(output / "runtime_paths.json", {"source_root": str(Path(source_root).resolve())})
    json_write(run_output / "frozen_roi_manifest.json", manifest)
    print("ROI cache bytes:", sum(p.stat().st_size for p in output.rglob("*.npy")), flush=True)
    return output / "manifest.json"


class ROISliceDataset:
    def __init__(self, manifest, root, length, seed=42, context_mm=2.5, augment=True):
        self.root, self.length, self.seed = Path(root), length, seed
        self.context_mm, self.augment, self.epoch = context_mm, augment, 0
        train = set(manifest["splits"]["train"])
        self.cases = [c for c in manifest["cases"] if c["id"] in train]
        if any(not c.get("roi_prepared") for c in self.cases):
            raise ValueError("Training patient has no ROI cache")
        self.instances = [(c, obj) for c in self.cases for obj in c["roi_instances"]]
        self.small = [(c, obj) for c, obj in self.instances if obj["diameter_mm"] < 10]
        self._cache = {}

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        import torch
        rng = np.random.default_rng(self.seed + self.epoch * self.length + index)
        category = rng.random()
        pool = self.small if category < 0.4 and self.small else self.instances if category < 0.65 else []
        instance = None
        if pool:
            case, instance = pool[int(rng.integers(len(pool)))]
        else:
            case = self.cases[int(rng.integers(len(self.cases)))]
        if case["id"] not in self._cache:
            if len(self._cache) >= 4:
                self._cache.pop(next(iter(self._cache)))
            self._cache[case["id"]] = (np.load(self.root / case["x"], mmap_mode="r"), np.load(self.root / case["y"], mmap_mode="r"))
        x, y = self._cache[case["id"]]
        if instance:
            z = int(rng.integers(instance["z_min"], instance["z_max"]))
        else:
            choices = (case["negative_liver_slices"] or case["liver_slices"]) if category < 0.9 else []
            z = int(rng.choice(choices)) if choices else int(rng.integers(len(x)))
        step = max(1, int(round(self.context_mm / case["spacing"][2])))
        neighbors = np.clip(z + np.arange(-2, 3) * step, 0, len(x) - 1)
        inputs, target = np.array(x[neighbors], dtype=np.float32), np.array(y[z], dtype=np.int64)
        if self.augment:
            size = target.shape[0]
            if rng.random() < 0.35:
                if instance:
                    a, b, c, d = instance["pixel_box"]
                    points = np.argwhere(target[a:b, c:d] == 2)
                    points = points + [a, c] if len(points) else np.argwhere(target == 2)
                else:
                    points = np.argwhere(target == 1)
                center = points[int(rng.integers(len(points)))] if len(points) else np.array([size // 2, size // 2])
                side = int(rng.integers(max(16, size // 2), size + 1))
                a, c = np.clip(center - side // 2, 0, size - side)
                from scipy.ndimage import zoom
                inputs = zoom(inputs[:, a:a + side, c:c + side], (1, size / side, size / side), order=1, prefilter=False)
                target = zoom(target[a:a + side, c:c + side], (size / side, size / side), order=0, prefilter=False)
            for axis in (1, 2):
                if rng.random() < 0.5:
                    inputs, target = np.flip(inputs, axis), np.flip(target, axis - 1)
            k = int(rng.integers(4))
            inputs, target = np.rot90(inputs, k, axes=(1, 2)), np.rot90(target, k)
            inputs = np.power(inputs.clip(0, 1), rng.uniform(.85, 1.15))
            inputs += rng.normal(0, .01, inputs.shape).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(inputs.clip(0, 1))), torch.from_numpy(np.ascontiguousarray(target))


def evaluate_roi(model, manifest, root, split, device, batch_size=4, tumor_threshold=.5,
                 context_mm=2.5, deadline=None, output=None):
    import time
    if split != "validation":
        raise ValueError("V2 job scores development patients only; use a separately declared confirmatory evaluation later")
    root = Path(root)
    source_root = json_read(root / "runtime_paths.json")["source_root"]
    rows = []
    for case in manifest["cases"]:
        if case["id"] not in manifest["splits"]["validation"]:
            continue
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeBudgetExceeded("ROI validation stopped at the deadline; partial results do not select a checkpoint")
        image_path, label_path = source_paths(case, source_root)
        volume = load_volume(image_path)
        true = load_label(label_path, volume)
        coarse = np.load(root / case["coarse"])["mask"]
        gate = np.load(root / case["gate"], mmap_mode="r")
        x = np.load(root / case["x"], mmap_mode="r")
        pred = roi_prediction(model, x, case, coarse, gate, device, batch_size, tumor_threshold, context_mm, deadline)
        row = {"id": case["id"], **case_metrics(pred, true, case["spacing"])}
        rows.append(row)
        if output:
            json_write(Path(output) / "cases" / f"{case['id']}.json", row)
            write_diagnostic(volume.image, true, pred, case["spacing"],
                Path(output) / "diagnostics" / (case["id"] + ".png"))
        print(f"V2 validation {case['id']}: tumor Dice={row['tumor']['dice']}", flush=True)
    summary = summarize(rows)
    if output:
        json_write(Path(output) / "summary.json", summary)
    return summary


def write_diagnostic(ct, true, pred, spacing, path):
    """Reference-selected display slices only; never used to crop prediction inputs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import overlay_image
    totals = np.count_nonzero(true == 2, axis=(0, 1))
    z = int(np.argmax(totals)) if totals.max() else ct.shape[2] // 2
    # Limit the display-only component scan to the reference organ extent;
    # inference itself never uses this reference-derived region.
    gt_box = region_box(true > 0, spacing, margin_mm=0)
    components, _ = ndimage.label(true[roi_slices(gt_box)] == 2, CONNECTIVITY) if gt_box else (np.zeros((1, 1, 1), np.uint8), 0)
    small_box = None
    for box in ndimage.find_objects(components):
        if max((s.stop - s.start) * p for s, p in zip(box, spacing)) < 10:
            small_box = tuple(slice(s.start + gt_box[2 * i], s.stop + gt_box[2 * i]) for i, s in enumerate(box))
            break
    fig, axes = plt.subplots(1, 4 if small_box else 2, figsize=(12 if small_box else 7, 3.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    reference_title = "Reference: tumor-rich slice" if totals.max() else "Reference: tumor-negative case"
    for ax, mask, title in zip(axes[:2], (true, pred), (reference_title, "Prediction: same slice")):
        ax.imshow(overlay_image(ct[:, :, z], mask[:, :, z]), aspect=float(spacing[1] / spacing[0]))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    if small_box:
        centers = [(s.start + s.stop - 1) // 2 for s in small_box]
        a = max(0, centers[0] - int(np.ceil(25 / spacing[0])))
        b = min(ct.shape[0], centers[0] + int(np.ceil(25 / spacing[0])) + 1)
        c = max(0, centers[1] - int(np.ceil(25 / spacing[1])))
        d = min(ct.shape[1], centers[1] + int(np.ceil(25 / spacing[1])) + 1)
        for ax, mask, title in zip(axes[2:], (true, pred), ("Reference: <10 mm lesion zoom", "Prediction: same physical field")):
            ax.imshow(overlay_image(ct[a:b, c:d, centers[2]], mask[a:b, c:d, centers[2]]), aspect=float(spacing[1] / spacing[0]))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle("Development diagnostic; display slice selected from reference", fontsize=10)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def predict_roi_file(checkpoint, image_path, output, model, state, device, settings, batch_size=2, progress=None):
    import time
    from .volume import encode_volume, save_mask
    from .metrics import volumetry
    started = time.monotonic()
    config = state["pipeline_metadata"]
    stage1_path = Path(checkpoint).with_name("stage1.pt")
    if not stage1_path.is_file() or sha256_file(stage1_path) != config["coarse_sha256"]:
        raise ValueError("V2 inference requires its verified stage1.pt next to best.pt")
    if settings["min_tumor_mm3"] != 0:
        raise ValueError("V2 has no validated small-component removal setting; use zero")
    seed_threshold = settings.get("component_seed_threshold", 0)
    if seed_threshold and settings["tta"]:
        raise ValueError("V2 component confidence calibration was declared without TTA")
    volume = load_volume(image_path)
    stage1, stage1_state, _ = load_checkpoint(stage1_path, str(device))
    x, _, crop = encode_volume(volume.image, stage1_state["size"])
    meta = {"shape": list(volume.image.shape), "crop": crop, "spacing": volume.spacing.tolist(), "affine": volume.affine.tolist()}
    coarse = predict_encoded(stage1, x, meta, device, batch_size, tumor_threshold=.5,
                             context_mm=stage1_state["training_config"]["context_mm"])
    del stage1, x
    box = region_box(largest_liver(coarse > 0), volume.spacing, config["roi_margin_mm"])
    fallback = box is None
    if box is None:
        a, b, c, d = body_crop(volume.image)
        box = [a, b, c, d, 0, volume.image.shape[2]]
    gate, _ = gate_roi(coarse, box, volume.spacing, config["gate_mm"])
    x, _ = encode_roi(volume.image, state["size"], box)
    meta = {"roi_box": box, "spacing": volume.spacing.tolist()}
    if seed_threshold:
        from .roi_calibration import predict_confident_roi
        pred = predict_confident_roi(model, x, meta, coarse, gate, device, batch_size,
            settings["tumor_threshold"], seed_threshold, state["training_config"]["context_mm"])
    else:
        pred = roi_prediction(model, x, meta, coarse, gate,
            device, batch_size, settings["tumor_threshold"], state["training_config"]["context_mm"], tta=settings["tta"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_mask(pred, volume, output / "segmentation.nii.gz")
    report = {"pipeline": PIPELINE, "model_sha256": settings["checkpoint_sha256"],
        "stage1_sha256": config["coarse_sha256"], "training_step": state["step"],
        "tumor_threshold": settings["tumor_threshold"], "component_seed_threshold": seed_threshold,
        "tta": settings["tta"], "roi_fallback": fallback,
        "runtime_seconds": time.monotonic() - started, "spatial_units": "mm", **volumetry(pred, volume.affine),
        "status": "V2 development model; independent confirmatory performance is not established"}
    json_write(output / "measurements.json", report)
    if progress:
        progress(1.0)
    return pred, volume, report


def resolve_roi_resume(value="", search_root="/kaggle/input", extraction_root="/kaggle/temp/liver_roi_resume"):
    import zipfile
    from .run_input import extract_run_zip
    def extract(path):
        return extract_run_zip(path, extraction_root, manifest_name="frozen_roi_manifest.json", checkpoint_name="latest.pt",
            optional_files=("best.pt", "stage1.pt", "parent_manifest.json", "best_validation.json", "training.jsonl"),
            optional_prefixes=("coarse_validation", "baseline_validation", "validation_best"))
    if value:
        path = Path(value)
        if path.is_file() and path.suffix.lower() == ".zip":
            return extract(path)
        if (path / "latest.pt").is_file() and (path / "frozen_roi_manifest.json").is_file():
            return path
        raise ValueError("RESUME_V2_RUN must point to a V2 output directory or its ZIP")
    root = Path(search_root)
    folders = [p.parent for p in root.rglob("frozen_roi_manifest.json") if (p.parent / "latest.pt").is_file()]
    if len(folders) == 1:
        return folders[0]
    if len(folders) > 1:
        raise ValueError("Multiple V2 saved runs found; set RESUME_V2_RUN explicitly")
    archives = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".zip":
            continue
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
                if any(name.endswith("/frozen_roi_manifest.json") or name == "frozen_roi_manifest.json" for name in names):
                    archives.append(path)
        except zipfile.BadZipFile:
            continue
    if len(archives) == 1:
        return extract(archives[0])
    if len(archives) > 1:
        raise ValueError("Multiple V2 result ZIPs found; set RESUME_V2_RUN explicitly")
    return None


def baseline_report(manifest_path, output):
    """V1 threshold-0.5 development baseline and crop coverage diagnostics."""
    manifest, root = open_manifest(manifest_path)
    source_root = json_read(root / "runtime_paths.json")["source_root"]
    output = Path(output)
    rows = []
    for case in manifest["cases"]:
        if case["id"] not in manifest["splits"]["validation"]:
            continue
        volume = load_volume(source_paths(case, source_root)[0])
        true = load_label(source_paths(case, source_root)[1], volume)
        coarse = np.load(root / case["coarse"])["mask"]
        row = {"id": case["id"], **case_metrics(coarse, true, case["spacing"])}
        rows.append(row)
        json_write(output / "cases" / (case["id"] + ".json"), row)
        write_diagnostic(volume.image, true, coarse, case["spacing"], output / "diagnostics" / (case["id"] + ".png"))
    summary = summarize(rows)
    json_write(output / "summary.json", summary)
    json_write(output / "crop_coverage.json", {c["id"]: c["validation_roi_diagnostic"] for c in manifest["cases"]
        if c["id"] in manifest["splits"]["validation"]})
    return summary


def train_roi(manifest_path, stage1_checkpoint, output, epochs=40, steps_per_epoch=250, batch_size=4,
              lr=8e-5, workers=2, device="cuda", max_hours=5.5, resume=None, val_every=4):
    from .train import train
    from .inference import load_checkpoint
    manifest, _ = open_manifest(manifest_path)
    if manifest.get("roi_protocol", {}).get("pipeline") != PIPELINE:
        raise ValueError("V2 requires its liver-ROI manifest")
    if sha256_file(stage1_checkpoint) != manifest["roi_protocol"]["coarse_sha256"]:
        raise ValueError("Organ locator identity differs from the ROI caches")
    # Keep the coarse model paired with the fine model for future local inference.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "stage1.pt"
    if destination.resolve() != Path(stage1_checkpoint).resolve():
        if destination.exists() and sha256_file(destination) != sha256_file(stage1_checkpoint):
            raise ValueError("A different organ locator is already staged in the V2 run")
        if not destination.exists():
            shutil.copy2(stage1_checkpoint, destination)
    pipeline = {**manifest["roi_protocol"], "implementation_identity": object_hash({name: sha256_file(Path(__file__).with_name(name))
        for name in ("roi.py", "train.py", "model.py", "volume.py", "metrics.py", "inference.py")})}
    return train(manifest_path, output, encoder="resnet34", pretrained=False, epochs=epochs,
        steps_per_epoch=steps_per_epoch, batch_size=batch_size, lr=lr, workers=workers, device=device,
        max_hours=max_hours, resume=resume, val_every=val_every, initial_checkpoint=stage1_checkpoint,
        pipeline_metadata=pipeline, dataset_factory=ROISliceDataset, validation_fn=evaluate_roi,
        score_fn=detection_score)


def export_roi_bundle(output):
    import zipfile
    output = Path(output)
    if not (output / "best.pt").is_file():
        report = {"has_selected_model": False, "reason": "No complete validation cohort yet; resume latest.pt"}
        json_write(output / "development_comparison.json", report)
        return report
    best = json_read(output / "best_validation.json")
    baseline = json_read(output / "baseline_validation/summary.json")
    summary = best["summary"]
    baseline_score, score = detection_score(baseline), detection_score(summary)
    small_base = baseline["size_strata"]["lt10mm"]["sensitivity"]
    small = summary["size_strata"]["lt10mm"]["sensitivity"]
    promising = (score > baseline_score and small is not None and small_base is not None and small > small_base
                 and summary["lesion_f1"] >= baseline["lesion_f1"])
    report = {"has_selected_model": True, "selected_step": best["step"], "v1_development_score": baseline_score,
        "v2_development_score": score, "passes_development_gate": promising,
        "gate_definition": "higher combined score AND higher small-lesion recall AND non-decreasing lesion F1 on validation",
        "v1_validation": baseline, "v2_validation": summary,
        "independent_test": "Not performed for V2. V1 test patients are exposed and excluded from this job."}
    json_write(output / "development_comparison.json", report)
    json_write(output / "inference_config.json", {"checkpoint_sha256": sha256_file(output / "best.pt"),
        "tumor_threshold": .5, "tta": False, "min_tumor_mm3": 0,
        "status": "V2 development candidate; independent confirmatory performance not established"})
    with zipfile.ZipFile(output / "inference_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("best.pt", "stage1.pt", "inference_config.json", "best_validation.json", "development_comparison.json", "frozen_roi_manifest.json"):
            z.write(output / name, "liver_roi_v2/" + name)
    return report
