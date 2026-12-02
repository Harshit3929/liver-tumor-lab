"""Fixed validation-only confidence calibration for the verified V2 model."""
from __future__ import annotations

import math
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

import numpy as np
from scipy import ndimage

from .data import open_manifest, source_paths
from .inference import TimeBudgetExceeded, load_checkpoint, probability_batches
from .metrics import CONNECTIVITY, case_metrics, summarize
from .roi import PIPELINE, compose_prediction, encode_roi, gate_roi, largest_liver, region_box, write_diagnostic
from .utils import json_read, json_write, object_hash, sha256_file
from .volume import body_crop, load_label, load_volume, save_mask

EXPECTED_MODEL = "26acb806ebaf484591682fea0c5521f25b32cbce36ca99924a5e7a353683eb1a"
EXPECTED_LOCATOR = "3f61878217adc3c03d16e8bdfcb29daca48649eba98afa4b12afd0f7971f7719"
EXPECTED_MANIFEST = "6a3afa6be11c03cf6fffb2dd40640bba7a2db415c63a15e5715f41af9c6e8b44"
GRID = tuple({"tumor_threshold": low, "component_seed_threshold": seed}
             for low in (.5, .6) for seed in (0., .8, .9))
GUARDS = {"max_small_detections_lost": 1, "max_total_detections_lost": 4,
          "max_tumor_dice_drop": .02, "min_fp_fraction_reduction": .25,
          "target_fp_per_patient": 4.0, "require_non_decreasing_lesion_f1": True}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def variant_name(candidate):
    return f"threshold{candidate['tumor_threshold']:.2f}_seed{candidate['component_seed_threshold']:.2f}"


def confident_tumor(probability, organ, gate, threshold=.5, seed_threshold=0):
    """Keep a low-threshold 26-connected component if it contains a strong seed.

    Confidence is tested on the native grid, inside the predicted organ gate.
    No minimum lesion size or reference annotation is used.
    """
    if not 0 < threshold < 1 or not (seed_threshold == 0 or threshold <= seed_threshold < 1):
        raise ValueError("Seed confidence must be zero (disabled) or at least the tumor threshold and below one")
    if probability.shape != organ.shape or probability.shape != gate.shape:
        raise ValueError("Probability, predicted-organ, and gate geometry differ")
    mask = (probability >= threshold) & organ & gate
    if seed_threshold == 0 or not mask.any():
        return mask
    components, count = ndimage.label(mask, CONNECTIVITY)
    keep = np.zeros(count + 1, dtype=bool)
    # Exact connected-component hysteresis: weak voxels survive only when their
    # own component contains a strong voxel. Seeds outside the gate cannot help.
    keep[np.unique(components[(probability >= seed_threshold) & mask])] = True
    keep[0] = False
    return keep[components]


def predict_fields(model, x, meta, device, batch_size=4, context_mm=2.5, deadline=None,
                   directory=None):
    shape = tuple(meta["roi_box"][i + 1] - meta["roi_box"][i] for i in (0, 2, 4))
    local = {"shape": shape, "crop": [0, shape[0], 0, shape[1]], "spacing": meta["spacing"]}
    if directory is None:
        probability, organ = np.empty(shape, np.float32), np.empty(shape, bool)
    else:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        probability = np.lib.format.open_memmap(directory / "tumor_probability.npy", mode="w+", dtype=np.float32, shape=shape)
        organ = np.lib.format.open_memmap(directory / "fine_organ.npy", mode="w+", dtype=bool, shape=shape)
    for zs, liver_prob, tumor_prob in probability_batches(model, x, local, device, batch_size,
            context_mm=context_mm, tta=False, deadline=deadline):
        probability[:, :, zs] = np.moveaxis(tumor_prob, 0, -1)
        organ[:, :, zs] = np.moveaxis(liver_prob >= .5, 0, -1)
    if directory is not None:
        probability.flush()
        organ.flush()
    return probability, organ


def compose_fields(coarse, probability, organ, gate, box, threshold=.5, seed_threshold=0):
    tumor = confident_tumor(probability, organ, gate, threshold, seed_threshold)
    fine = organ.astype(np.uint8)
    fine[tumor] = 2
    return compose_prediction(coarse, fine, gate, box)


def predict_confident_roi(model, x, meta, coarse, gate, device, batch_size=4,
                          threshold=.5, seed_threshold=0, context_mm=2.5):
    probability, organ = predict_fields(model, x, meta, device, batch_size, context_mm)
    return compose_fields(coarse, probability, organ, gate, meta["roi_box"], threshold, seed_threshold)


def guard_result(candidate, baseline_candidate, guards=GUARDS):
    summary, baseline = candidate["summary"], baseline_candidate["summary"]
    require(summary["n_cases"] == baseline["n_cases"] and summary["n_tumor_positive"] == baseline["n_tumor_positive"], "Patient cohort mismatch")
    require(all(summary["size_strata"][k]["total"] == baseline["size_strata"][k]["total"]
                for k in baseline["size_strata"]), "Reference lesion cohort mismatch")
    small, old_small = summary["size_strata"]["lt10mm"], baseline["size_strata"]["lt10mm"]
    require(small["total"] == old_small["total"] and old_small["total"] > 0, "Small-lesion cohort mismatch")
    detected = sum(v["detected"] for v in summary["size_strata"].values())
    old_detected = sum(v["detected"] for v in baseline["size_strata"].values())
    old_small_ids = set(baseline_candidate["detected_small_reference_lesions"])
    small_ids = set(candidate["detected_small_reference_lesions"])
    old_ids = set(baseline_candidate["detected_reference_lesions"])
    ids = set(candidate["detected_reference_lesions"])
    require(len(old_small_ids) == old_small["detected"] and len(small_ids) == small["detected"], "Small-lesion identity/count mismatch")
    require(len(old_ids) == old_detected and len(ids) == detected, "Detected lesion identity/count mismatch")
    checks = {
        "small_lesion_retention": small["detected"] >= old_small["detected"] - guards["max_small_detections_lost"],
        "total_lesion_retention": detected >= old_detected - guards["max_total_detections_lost"],
        "baseline_small_lesion_retention": len(old_small_ids - small_ids) <= guards["max_small_detections_lost"],
        "baseline_total_lesion_retention": len(old_ids - ids) <= guards["max_total_detections_lost"],
        "tumor_dice_retention": summary["tumor_positive_case_dice"]["mean"] >= baseline["tumor_positive_case_dice"]["mean"] - guards["max_tumor_dice_drop"],
        "lesion_f1_retention": summary["lesion_f1"] >= baseline["lesion_f1"],
        "fp_reduction": summary["false_positive_lesions_per_patient"] <= baseline["false_positive_lesions_per_patient"] * (1 - guards["min_fp_fraction_reduction"]),
    }
    return {"passes": all(checks.values()), "checks": checks,
            "lost_baseline_small_lesions": sorted(old_small_ids - small_ids),
            "lost_baseline_reference_lesions": sorted(old_ids - ids),
            "target_fp_achieved": summary["false_positive_lesions_per_patient"] <= guards["target_fp_per_patient"]}


def choose_candidate(candidates, baseline, guards=GUARDS):
    require(len(candidates) > 0, "No complete candidates")
    baseline_candidates = [c for c in candidates if c["tumor_threshold"] == .5 and c["component_seed_threshold"] == 0]
    require(len(baseline_candidates) == 1, "Exactly one original V2 comparator is required")
    compare_metrics(baseline_candidates[0]["summary"], baseline, "selection.baseline")
    annotated = [{**c, "guard": guard_result(c, baseline_candidates[0], guards)} for c in candidates]
    eligible = [c for c in annotated if c["guard"]["passes"]]
    # Python's stable min preserves the declared simpler-first order for ties.
    selected = min(eligible, key=lambda c: (c["summary"]["false_positive_lesions_per_patient"],
        -c["summary"]["lesion_f1"], -c["summary"]["tumor_positive_case_dice"]["mean"])) if eligible else next(c for c in annotated if c["tumor_threshold"] == .5 and c["component_seed_threshold"] == 0)
    return annotated, selected


def resolve_v2_input(value="", search_root="/kaggle/input", extraction_root="/kaggle/temp/roi_fp_input"):
    from .run_input import extract_run_zip
    required = ("best.pt", "stage1.pt", "frozen_roi_manifest.json", "best_validation.json",
                "coarse_validation", "validation_best/cases")
    def check(path):
        require(all((path / name).exists() for name in required),
            "Attach the complete results_of_v2.zip/run, including coarse_validation and validation_best/cases; the compact inference bundle is insufficient")
        return path
    def extract(path):
        return check(extract_run_zip(path, extraction_root, manifest_name="frozen_roi_manifest.json", checkpoint_name="best.pt",
            optional_files=("stage1.pt", "best_validation.json", "inference_config.json", "source_identity.json"),
            optional_prefixes=("coarse_validation", "validation_best/cases")))
    if value:
        path = Path(value)
        return extract(path) if path.is_file() and path.suffix.lower() == ".zip" else check(path)
    root = Path(search_root)
    folders = [p.parent for p in root.rglob("frozen_roi_manifest.json") if all((p.parent / n).exists() for n in required)]
    if folders:
        require(len(folders) == 1, "Multiple V2 runs found; set INPUT_RUN explicitly")
        return check(folders[0])
    archives = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".zip":
            continue
        try:
            with zipfile.ZipFile(path) as z:
                names = {PurePosixPath(n.replace("\\", "/")) for n in z.namelist()}
                if any(n.name == "frozen_roi_manifest.json" and n.parent / "best.pt" in names
                       and any(p.is_relative_to(n.parent / "coarse_validation") for p in names) for n in names):
                    archives.append(path)
        except zipfile.BadZipFile:
            continue
    require(len(archives) == 1, "Attach exactly one complete V2 run ZIP or set INPUT_RUN explicitly")
    return extract(archives[0])


def validate_run(run):
    run = Path(run)
    manifest, _ = open_manifest(run / "frozen_roi_manifest.json")
    require(manifest["identity"] == EXPECTED_MANIFEST, "Use the audited V2 frozen ROI manifest")
    require(sha256_file(run / "best.pt") == EXPECTED_MODEL, "Use V2 epoch-32 best.pt, not latest.pt or V1")
    require(sha256_file(run / "stage1.pt") == EXPECTED_LOCATOR, "V1 locator identity changed")
    best = json_read(run / "best_validation.json")
    require(best["step"] == 8000, "Unexpected selected checkpoint")
    require(best["summary"]["size_strata"]["lt10mm"] == {"total": 35, "detected": 22, "sensitivity": 22/35}, "Unexpected V2 small-lesion baseline")
    return manifest, best["summary"]


def compare_metrics(actual, expected, name="metrics"):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare_metrics(actual[key], value, name + "." + key)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"Length differs: {name}")
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare_metrics(a, b, name + f"[{i}]")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(isinstance(actual, (int, float)) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-11), f"V2 baseline mismatch: {name}")
    else:
        require(actual == expected, f"V2 baseline mismatch: {name}")


def cache_fields(model, state, case, volume, coarse, cache, device, batch_size, deadline):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    identity = object_hash({"model": EXPECTED_MODEL, "manifest": EXPECTED_MANIFEST,
        "case": case, "context_mm": state["training_config"]["context_mm"],
        "implementation": implementation_identity()})
    names = ("tumor_probability.npy", "fine_organ.npy", "gate.npy")
    marker = cache / "complete.json"
    if marker.is_file():
        saved = json_read(marker)
        require(saved["identity"] == identity, "Scratch probability cache belongs to different code/settings")
        require(all((cache / n).is_file() and sha256_file(cache / n) == saved["sha256"][n] for n in names), "Scratch probability cache is incomplete or changed")
    else:
        box = region_box(largest_liver(coarse > 0), volume.spacing, 20)
        if box is None:
            a, b, c, d = body_crop(volume.image)
            box = [a, b, c, d, 0, volume.image.shape[2]]
        require(box == case["roi_box"], "Saved validation crop does not match the predicted locator mask")
        gate, _ = gate_roi(coarse, box, volume.spacing, 5)
        np.save(cache / "gate.npy", gate)
        require(sha256_file(cache / "gate.npy") == case["gate_sha256"], "V2 predicted-liver gate was not reproduced")
        x, _ = encode_roi(volume.image, 448, box)
        np.save(cache / "encoded.npy", x)
        require(sha256_file(cache / "encoded.npy") == case["x_sha256"], "V2 ROI image encoding was not reproduced")
        # Keep interpolation in float32: float16 rounding can change threshold masks.
        fields = predict_fields(model, x, case, device, batch_size,
            state["training_config"]["context_mm"], deadline, cache)
        del fields, x, gate
        json_write(marker, {"identity": identity, "sha256": {n: sha256_file(cache / n) for n in names}})
    return tuple(np.load(cache / n, mmap_mode="r", allow_pickle=False) for n in names)


def implementation_identity():
    return object_hash({name: sha256_file(Path(__file__).with_name(name)) for name in
        ("roi_calibration.py", "roi.py", "inference.py", "metrics.py", "volume.py", "model.py", "settings.py")})


def checked_volume(case, source_root):
    image_path, label_path = source_paths(case, source_root)
    for path, key in ((image_path, "image"), (label_path, "label")):
        require(sha256_file(path) == case[key + "_sha256"], f"Frozen source changed: {case['id']} {key}")
    volume = load_volume(image_path)
    require(list(volume.image.shape) == case["shape"] and np.allclose(volume.affine, case["affine"], atol=1e-3), "Frozen source geometry changed")
    return volume, load_label(label_path, volume)


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeBudgetExceeded("Calibration budget reached. Save outputs; incomplete cohorts never select settings. Rerun with the same inputs/code to continue.")


def calibrate_v2(run, source_root, output, cache, device="cuda", batch_size=4, max_hours=3, split="validation"):
    require(split == "validation", "This V2 calibration job may read validation patients only")
    require(max_hours > 0 and batch_size > 0, "Positive time/batch limits required")
    run, output, cache = Path(run), Path(output), Path(cache)
    manifest, baseline = validate_run(run)
    model, state, dev = load_checkpoint(run / "best.pt", device)
    require(state["pipeline_metadata"]["pipeline"] == PIPELINE and state["manifest_identity"] == manifest["identity"], "Wrong V2 pipeline/checkpoint")
    protocol = {"checkpoint_sha256": EXPECTED_MODEL, "coarse_sha256": EXPECTED_LOCATOR,
        "manifest_identity": manifest["identity"], "split": "validation", "grid": GRID,
        "guards": GUARDS, "tta": False, "min_tumor_mm3": 0,
        "component_rule": "Keep 26-connected low-threshold tumor component only if it contains a >= seed-threshold voxel inside the predicted liver gate; zero disables seed requirement",
        "selection": "Among complete candidates passing all guards, lowest FP/patient, then highest lesion F1, then highest tumor Dice; ties retain declared order. If none pass, retain original V2.",
        "training_implementation_identity": state["pipeline_metadata"]["implementation_identity"],
        "implementation_identity": implementation_identity()}
    identity = object_hash(protocol)
    protocol["grid"] = list(protocol["grid"])
    # JSON round-trip changes tuples to lists, so identity uses that serialized form.
    require(identity == object_hash(protocol), "Protocol serialization mismatch")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists():
        require(object_hash(json_read(output / "protocol.json")) == identity, "Existing output uses a different fixed protocol")
    json_write(output / "protocol.json", protocol)
    json_write(output / "frozen_roi_manifest.json", manifest)
    started = time.monotonic()
    deadline = started + max_hours * 3600
    val_ids = set(manifest["splits"]["validation"])
    ordered_cases = [c for c in manifest["cases"] if c["id"] in val_ids]
    rows = {variant_name(c): [] for c in GRID}
    try:
        for index, case in enumerate(ordered_cases):
            check_deadline(deadline)
            cid = case["id"]
            paths = {variant_name(c): output / "candidates" / variant_name(c) / "cases" / f"{cid}.json" for c in GRID}
            has_fields = all((cache / cid / n).is_file() for n in
                ("complete.json", "tumor_probability.npy", "fine_organ.npy", "gate.npy"))
            complete = has_fields and all(p.is_file() and json_read(p).get("calibration_identity") == identity for p in paths.values())
            if not complete:
                volume, true = checked_volume(case, source_root)
                coarse_path = run / "coarse_validation" / f"{cid}.npz"
                require(sha256_file(coarse_path) == case["coarse_sha256"], "Saved locator mask checksum changed")
                with np.load(coarse_path, allow_pickle=False) as packed:
                    coarse = packed["mask"]
                require(coarse.shape == tuple(case["shape"]), "Saved locator geometry changed")
                probability, organ, gate = cache_fields(model, state, case, volume, coarse, cache / cid, dev, batch_size, deadline)
                for candidate in GRID:
                    check_deadline(deadline)
                    name = variant_name(candidate)
                    pred = compose_fields(coarse, probability, organ, gate, case["roi_box"],
                        candidate["tumor_threshold"], candidate["component_seed_threshold"])
                    row = {"id": cid, **case_metrics(pred, true, case["spacing"], lesion_details=True)}
                    if candidate == GRID[0]:
                        compare_metrics(row, json_read(run / "validation_best/cases" / f"{cid}.json"), cid)
                        save_mask(pred, volume, output / "baseline/predictions" / f"{cid}.nii.gz")
                        write_diagnostic(volume.image, true, pred, case["spacing"], output / "baseline/diagnostics" / f"{cid}.png")
                    row["calibration_identity"] = identity
                    json_write(paths[name], row)
                    print(f"{index + 1}/20 {cid} {name}: Dice={row['tumor']['dice']} FP={row['lesions']['false_positives']}", flush=True)
                    del pred
                del probability, organ, gate, coarse, true, volume
            for name, path in paths.items():
                row = json_read(path)
                require(row["calibration_identity"] == identity, "Per-case calibration identity mismatch")
                require(row["id"] == cid, "Per-case patient identity mismatch")
                if name == variant_name(GRID[0]):
                    compare_metrics(row, json_read(run / "validation_best/cases" / f"{cid}.json"), cid)
                rows[name].append(row)
            json_write(output / "progress.json", {"status": "validation_grid", "completed_patients": index + 1,
                "total_patients": len(ordered_cases), "elapsed_seconds": time.monotonic() - started})
        candidates = []
        for candidate in GRID:
            name = variant_name(candidate)
            require(len(rows[name]) == len(val_ids), "Partial validation cohort; selection refused")
            summary = summarize(rows[name])
            if candidate == GRID[0]:
                compare_metrics(summary, baseline, "baseline_summary")
            json_write(output / "candidates" / name / "summary.json", summary)
            details = [(row["id"] + "#" + str(obj["reference_component"]), obj)
                for row in rows[name] for obj in row["lesions"]["reference_instances"] if obj["detected"]]
            candidates.append({**candidate, "name": name, "summary": summary,
                "detected_reference_lesions": sorted(key for key, obj in details),
                "detected_small_reference_lesions": sorted(key for key, obj in details if obj["size_stratum"] == "lt10mm")})
        annotated, selected = choose_candidate(candidates, baseline)
        selection = {"calibration_identity": identity, "protocol": protocol, "candidates": annotated, "selected": selected,
            "passes_fp_reduction_gate": selected["guard"]["passes"], "baseline_reproduced": True,
            "independent_test": "Not performed. Original V1 test patients are exposed and excluded from this job.",
            "status": "validation_candidate_selected" if selected["guard"]["passes"] else "no_candidate_passed_original_v2_retained"}
        json_write(output / "selection.json", selection)
        # Reconstruct and export the selected full masks from saved float32 fields.
        # These are complete native-grid predictions, not just favorable screenshots.
        export_selected(run, source_root, output, cache, manifest, selected, identity, deadline)
        model_dir = output / "model"
        model_dir.mkdir(exist_ok=True)
        for name in ("best.pt", "stage1.pt"):
            destination = model_dir / name
            if destination.exists():
                require(sha256_file(destination) == sha256_file(run / name), "Existing exported model changed")
            else:
                shutil.copy2(run / name, destination)
        json_write(model_dir / "inference_config.json", {"checkpoint_sha256": EXPECTED_MODEL,
            "tumor_threshold": selected["tumor_threshold"], "component_seed_threshold": selected["component_seed_threshold"],
            "tta": False, "min_tumor_mm3": 0, "calibration_identity": identity,
            "status": selection["status"] + "; development result, independent performance unmeasured"})
        json_write(output / "progress.json", {"status": "completed", "completed_patients": len(ordered_cases),
            "elapsed_seconds": time.monotonic() - started, "passes_fp_reduction_gate": selected["guard"]["passes"]})
        with zipfile.ZipFile(output / "inference_bundle.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in (*model_dir.glob("*"), output / "selection.json", output / "protocol.json"):
                bundle.write(path, "liver_roi_v2_calibrated/" + path.name)
        return selection
    except TimeBudgetExceeded:
        json_write(output / "progress.json", {"status": "budget_reached_incomplete", "elapsed_seconds": time.monotonic() - started,
            "message": "No completed model handoff yet; preserve outputs and resume unchanged protocol"})
        raise


def export_selected(run, source_root, output, cache, manifest, selected, identity, deadline):
    for case in manifest["cases"]:
        if case["id"] not in manifest["splits"]["validation"]:
            continue
        check_deadline(deadline)
        cid = case["id"]
        expected = json_read(output / "candidates" / selected["name"] / "cases" / f"{cid}.json")
        volume, true = checked_volume(case, source_root)
        directory = cache / cid
        require((directory / "complete.json").is_file(), "Selected prediction needs its scratch probability cache; rerun this case in the same session")
        saved = json_read(directory / "complete.json")
        names = ("tumor_probability.npy", "fine_organ.npy", "gate.npy")
        require(all(sha256_file(directory / n) == saved["sha256"][n] for n in names), "Selected probability cache checksum mismatch")
        probability, organ, gate = (np.load(directory / n, mmap_mode="r", allow_pickle=False) for n in names)
        coarse_path = run / "coarse_validation" / f"{cid}.npz"
        require(sha256_file(coarse_path) == case["coarse_sha256"], "Selected coarse mask checksum mismatch")
        with np.load(coarse_path, allow_pickle=False) as packed:
            coarse = packed["mask"]
        pred = compose_fields(coarse, probability, organ, gate, case["roi_box"], selected["tumor_threshold"], selected["component_seed_threshold"])
        row = {"id": cid, **case_metrics(pred, true, case["spacing"], lesion_details=True), "calibration_identity": identity}
        compare_metrics(row, expected, "selected_export." + cid)
        save_mask(pred, volume, output / "selected/predictions" / f"{cid}.nii.gz")
        write_diagnostic(volume.image, true, pred, case["spacing"], output / "selected/diagnostics" / f"{cid}.png")
        json_write(output / "selected/cases" / f"{cid}.json", row)
        print(f"Exported full selected mask: {cid}", flush=True)
        del probability, organ, gate, coarse, true, volume, pred
    json_write(output / "selected/summary.json", selected["summary"])
