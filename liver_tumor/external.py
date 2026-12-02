"""Frozen, patient-sampled external CRLM evaluation. No fitting or selection."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import time
import zipfile

import numpy as np

from .dicom_external import GeometryError, convert_patient, write_conversion_diagnostic
from .inference import predict_file, TimeBudgetExceeded
from .metrics import case_metrics, summarize
from .roi import write_diagnostic
from .roi_calibration import EXPECTED_MODEL, EXPECTED_LOCATOR, compare_metrics, implementation_identity as calibration_implementation
from .settings import inference_settings
from .utils import json_read, json_write, object_hash, sha256_file
from .volume import load_volume, load_label

COLLECTION = "colorectal_liver_metastases"
COLLECTION_URL = "https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/"
COLLECTION_DOI = "10.7937/QXK2-QG03"
CALIBRATION_ID = "d90b6e6645d1cdaee7e29e49686ffd1dbe4607f1f59dac3a7278dd784e84e88a"
CALIBRATION_CODE = "656ed57056bba3d67ba48d047f4efedde53fea8933a1ef1161b1f75d4028b96d"
SEED = "crlm-confirm-v2-20261130"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_candidate(model_dir, frozen):
    model_dir = Path(model_dir)
    require(sha256_file(model_dir / "best.pt") == EXPECTED_MODEL == frozen["checkpoint_sha256"], "External job requires the frozen V2 epoch-32 model")
    require(sha256_file(model_dir / "stage1.pt") == EXPECTED_LOCATOR == frozen["coarse_sha256"], "Frozen locator changed")
    settings = inference_settings(model_dir / "best.pt")
    config = json_read(model_dir / "inference_config.json")
    require(config["calibration_identity"] == CALIBRATION_ID == frozen["calibration_identity"], "Wrong calibration selection")
    for key, expected in (("tumor_threshold", .5), ("component_seed_threshold", .9), ("tta", False), ("min_tumor_mm3", 0)):
        require(settings[key] == expected == frozen[key], "Changed frozen inference setting: " + key)
    require(calibration_implementation() == CALIBRATION_CODE, "Inference implementation changed since frozen calibration; do not silently retune the external experiment")
    return settings


def resolve_candidate(value="", search_root="/kaggle/input", extraction_root="/kaggle/temp/external_model"):
    from .run_input import extract_run_zip
    def normalize(path):
        model = path if (path / "best.pt").is_file() and (path / "stage1.pt").is_file() else path / "model"
        require(all((model / n).is_file() for n in ("best.pt", "stage1.pt", "inference_config.json")), "Attach results_config_v2.zip or its selected inference_bundle.zip")
        return model
    def extract(path):
        target = extract_run_zip(path, extraction_root, manifest_name="protocol.json", checkpoint_name="best.pt",
            optional_files=("stage1.pt", "inference_config.json", "model/stage1.pt", "model/inference_config.json"))
        # The generic ZIP extractor normalizes the selected best.pt to the root.
        for name in ("stage1.pt", "inference_config.json"):
            if not (target / name).exists() and (target / "model" / name).exists():
                shutil.copy2(target / "model" / name, target / name)
        return normalize(target)
    def choose_identical(paths):
        models = sorted({normalize(path).resolve() for path in paths}, key=str)
        if len(models) == 1:
            return models[0]
        fingerprints = set()
        for model in models:
            settings = inference_settings(model / "best.pt")
            config = json_read(model / "inference_config.json")
            fingerprints.add((settings["checkpoint_sha256"], sha256_file(model / "stage1.pt"),
                config.get("calibration_identity"), settings["tumor_threshold"],
                settings["component_seed_threshold"], settings["tta"], settings["min_tumor_mm3"]))
        require(len(fingerprints) == 1, "Multiple different frozen candidates found; set INPUT_RUN explicitly: "
                + ", ".join(str(p) for p in models))
        print(f"Found {len(models)} identical frozen candidate copies; using {models[0]}", flush=True)
        return models[0]
    if value:
        path = Path(value)
        return extract(path) if path.is_file() and path.suffix.lower() == ".zip" else normalize(path)
    root = Path(search_root)
    folders = []
    for path in root.rglob("inference_config.json"):
        try:
            if (json_read(path).get("calibration_identity") == CALIBRATION_ID
                    and all((path.parent / n).is_file() for n in ("best.pt", "stage1.pt"))):
                folders.append(path.parent)
        except (ValueError, OSError):
            continue
    if folders:
        return choose_identical(folders)
    archives = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".zip":
            continue
        try:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if PurePosixPath(info.filename).name == "inference_config.json" and info.file_size < 1024**2:
                        if json.loads(archive.read(info)).get("calibration_identity") == CALIBRATION_ID:
                            archives.append(path)
                            break
        except (ValueError, zipfile.BadZipFile):
            continue
    require(archives, "Attach results_config_v2.zip/selected model bundle, or set INPUT_RUN")
    return choose_identical([extract(path) for path in sorted(archives)])


def restore_output(value, output, expected_source, search_root="/kaggle/input",
                   extraction_root="/kaggle/temp/external_resume"):
    """Restore only known artifacts, never execute source from an attached ZIP."""
    from .run_input import extract_run_zip
    files = ("environment.json", "external_test_lock.json", "frozen_external_manifest.json",
        "frozen_candidate.json", "runtime_external_paths.json", "qc_progress.json", "exclusions.json",
        "progress.json", "external_results.json", "original_collection_metadata.json", "download_provenance.json")
    prefixes = ("candidate", "v1_control", "references", "conversion", "example_cts", "conversion_diagnostics")
    path = Path(value) if value else None
    if path is None:
        matches = [p.parent for p in Path(search_root).rglob("cohort_pre_pixel_lock.json") if (p.parent / "source_identity.json").is_file()]
        for archive in Path(search_root).rglob("*.zip"):
            try:
                with zipfile.ZipFile(archive) as z:
                    if any(PurePosixPath(n).name == "cohort_pre_pixel_lock.json" for n in z.namelist()):matches.append(archive)
            except zipfile.BadZipFile:
                continue
        require(len(matches) <= 1, "Multiple previous external runs found; set RESUME_OUTPUT")
        if not matches:return False
        path = matches[0]
    if path.is_file() and path.suffix.lower() == ".zip":
        path = extract_run_zip(path, extraction_root, manifest_name="cohort_pre_pixel_lock.json", checkpoint_name="source_identity.json",
            optional_files=files, optional_prefixes=prefixes)
    require(json_read(path / "source_identity.json")["external_source_sha256"] == expected_source, "Resume notebook/source differs from the original external job")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    known = [path / n for n in (*files, "cohort_pre_pixel_lock.json", "source_identity.json")]
    for name in prefixes:
        if (path / name).is_dir():known.extend(p for p in (path / name).rglob("*") if p.is_file())
    for source in known:
        if source.is_file():
            destination = output / source.relative_to(path)
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
    return True


def select_cohort(records, count=30, idc_version="unknown"):
    require(count > 0, "Positive patient count required")
    filtered = []
    for record in records:
        require(record["collection_id"] == COLLECTION and record["analysis_result_id"] is None, "Only original TCIA expert annotations may enter this cohort")
        require(record["Modality"] in ("CT", "SEG"), "Unexpected modality")
        pid = str(record["PatientID"])
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", pid) is not None, "Unsafe patient identifier")
        filtered.append(record)
    patients = sorted({r["PatientID"] for r in filtered}, key=lambda pid: (hashlib.sha256(f"{SEED}:{pid}".encode()).hexdigest(), pid))
    require(len(patients) >= count, "Insufficient original collection patients")
    chosen = [{"patient_id": pid, "series": sorted([r for r in filtered if r["PatientID"] == pid], key=lambda r: r["SeriesInstanceUID"])} for pid in patients[:count]]
    cohort = {"collection_id": COLLECTION, "source_url": COLLECTION_URL, "doi": COLLECTION_DOI,
        "idc_version": str(idc_version), "seed": SEED, "sampling": "First N SHA-256(seed:PatientID), before pixels/annotations/model outcomes; no replacements",
        "requested_patients": count, "available_patients": len(patients), "selected": chosen,
        "annotation_source": "Original TCIA expert DICOM-SEG only; analysis_result_id must be NULL",
        "qc": "One original CT and SEG series, matching study/instance references, binary Liver/Tumor labels, orthogonal regular geometry, nonempty reference masks, exact image-voxel duplicate check",
        "minimum_eligible": max(1, math.ceil(.8 * count)), "replacements_allowed": False}
    cohort["identity"] = object_hash(cohort)
    return cohort


def metadata_pair(patient):
    ct = [r for r in patient["series"] if r["Modality"] == "CT"]
    seg = [r for r in patient["series"] if r["Modality"] == "SEG"]
    if len(ct) != 1 or len(seg) != 1:
        raise GeometryError("Need one unambiguous original CT and one original SEG series")
    if ct[0]["StudyInstanceUID"] != seg[0]["StudyInstanceUID"]:
        raise GeometryError("CT and SEG metadata have different studies")
    return {"patient_id": patient["patient_id"], "study_uid": ct[0]["StudyInstanceUID"],
        "ct_series_uid": ct[0]["SeriesInstanceUID"], "seg_series_uid": seg[0]["SeriesInstanceUID"],
        "ct_instances": int(ct[0]["instanceCount"]), "seg_instances": int(seg[0]["instanceCount"])}


def get_cohort(client, output, count=30):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "cohort_pre_pixel_lock.json"
    if path.exists():
        saved = json_read(path)
        require(saved["requested_patients"] == count and saved["identity"] == object_hash({k:v for k,v in saved.items() if k != "identity"}), "Frozen cohort changed")
        require(saved["idc_version"] == str(client.get_idc_version()), "IDC version changed; preserve the original metadata snapshot")
        return saved
    table = client.sql_query('SELECT collection_id, analysis_result_id, PatientID, StudyInstanceUID, SeriesInstanceUID, Modality, instanceCount, license_short_name FROM "index" WHERE collection_id = \'colorectal_liver_metastases\' AND analysis_result_id IS NULL AND Modality IN (\'CT\', \'SEG\')')
    records = json.loads(table.to_json(orient="records"))
    cohort = select_cohort(records, count, client.get_idc_version())
    json_write(output / "original_collection_metadata.json", records)
    json_write(path, cohort)  # Written before any clinical pixel/annotation download.
    return cohort


def dataset_fingerprint(image):
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()


def check_deadline(deadline):
    if time.monotonic() >= deadline:
        raise TimeBudgetExceeded("External job budget reached between patients; preserve outputs and resume the same frozen job")


def prepare_external(client, cohort, raw, cache, output, known_fingerprints, deadline,
                     max_download_gib=6):
    raw, cache, output = Path(raw), Path(cache), Path(output)
    raw.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    pairs, exclusions = [], []
    for patient in cohort["selected"]:
        try:
            pairs.append(metadata_pair(patient))
        except GeometryError as error:
            exclusions.append({"id": patient["patient_id"], "phase": "metadata_before_prediction", "reason": str(error)})
    uids = [p[key] for p in pairs for key in ("ct_series_uid", "seg_series_uid")]
    require(uids, "No unambiguous original CT/SEG pairs")
    estimate = sum(float(client.get_series_size(uid)) for uid in uids) * 1e6
    require(estimate <= max_download_gib * 1024**3, "Frozen cohort exceeds download budget; do not choose easier replacement patients")
    require(shutil.disk_usage(raw).free > estimate * 4 + 1024**3, "Insufficient scratch storage for CT, conversion and temporary arrays")
    json_write(output / "download_provenance.json", {"estimated_series_bytes": estimate, "series_uids": uids,
        "provider": "NCI Imaging Data Commons AWS public original data", "collection_url": COLLECTION_URL})
    check_deadline(deadline)
    client.download_from_selection(downloadDir=str(raw), collection_id=COLLECTION,
        seriesInstanceUID=uids, analysis_results="exclude", source_bucket_location="aws",
        dirTemplate="%PatientID/%Modality_%SeriesInstanceUID", quiet=False, show_progress_bar=True)
    cases, seen = [], set()
    for index, pair in enumerate(pairs):
        check_deadline(deadline)
        cid = pair["patient_id"]
        directory = cache / cid
        try:
            files = sorted(p for p in (raw / cid).rglob("*") if p.is_file())
            require(files, f"Download missing for {cid}; transport failures are not patient exclusions")
            record = convert_patient(files, pair, directory)
            volume = load_volume(directory / "image.nii.gz")
            label = load_label(directory / "reference.nii.gz", volume)
            voxel_sha = dataset_fingerprint(volume.image)
            if voxel_sha in known_fingerprints or voxel_sha in seen:
                raise GeometryError("Exact canonical HU image duplicate of development data or another selected external patient")
            seen.add(voxel_sha)
            case = {"id": cid, "image": str((directory / "image.nii.gz").resolve()),
                "label": str((directory / "reference.nii.gz").resolve()), "shape": list(volume.image.shape),
                "affine": volume.affine.tolist(), "spacing": volume.spacing.tolist(),
                "image_sha256": record["image_sha256"], "label_sha256": record["reference_sha256"],
                "voxel_sha256": voxel_sha, "tumor_voxels": int((label == 2).sum()),
                "dicom_provenance": record}
            cases.append(case)
            json_write(output / "conversion" / f"{cid}.json", record)
            # Labels return with the output, allowing independent local rescoring.
            (output / "references").mkdir(exist_ok=True)
            shutil.copy2(directory / "reference.nii.gz", output / "references" / f"{cid}.nii.gz")
            write_conversion_diagnostic(volume.image, label, volume.spacing, output / "conversion_diagnostics" / f"{cid}.png")
            if index < 2:  # Predetermined examples, never chosen by model performance.
                (output / "example_cts").mkdir(exist_ok=True)
                shutil.copy2(directory / "image.nii.gz", output / "example_cts" / f"{cid}.nii.gz")
            print(f"External QC {cid}: geometry/source alignment passed", flush=True)
            del volume, label
        except (GeometryError, AttributeError) as error:
            exclusions.append({"id": cid, "phase": "conversion_before_prediction", "reason": f"{type(error).__name__}: {error}"})
            print(f"Pre-inference exclusion {cid}: {error}", flush=True)
        json_write(output / "qc_progress.json", {"eligible": [c["id"] for c in cases], "exclusions": exclusions,
            "prediction_started": False})
    json_write(output / "exclusions.json", exclusions)
    require(len(cases) >= cohort["minimum_eligible"], "Over 20% of the fixed cohort failed pre-inference QC; no model metrics will be opened. Inspect conversion logs.")
    manifest = {"dataset": COLLECTION, "cohort_identity": cohort["identity"], "cases": cases,
        "selected_patients": cohort["requested_patients"], "excluded": exclusions,
        "exact_voxel_duplicate_check": "Compared against all 131 original MSD/LiTS labeled images and eligible external cases; not an exhaustive resampled-image overlap test",
        "published_provenance": "MSKCC external cohort; LiTS contributor sites do not include MSKCC"}
    manifest["identity"] = object_hash(manifest)
    path = output / "frozen_external_manifest.json"
    if path.exists():
        prior = json_read(path)
        # Scratch directory prefixes may change across sessions. Cohort, input
        # bytes, geometry, references and exclusions must remain unchanged.
        def stable(m):
            return {"cohort": m["cohort_identity"], "exclusions": m["excluded"],
                "cases": [{k:c[k] for k in ("id", "image_sha256", "label_sha256", "voxel_sha256", "shape", "affine")} for c in m["cases"]]}
        compare_metrics(stable(manifest), stable(prior), "recreated_external_manifest")
        # Preserve the frozen identity; runtime paths travel separately.
        runtime = {c["id"]: {"image": c["image"], "label": c["label"]} for c in cases}
        json_write(output / "runtime_external_paths.json", runtime)
        return prior
    json_write(path, manifest)
    json_write(output / "runtime_external_paths.json", {c["id"]: {"image": c["image"], "label": c["label"]} for c in cases})
    return manifest


def code_identity():
    return object_hash({name: sha256_file(Path(__file__).with_name(name)) for name in
        ("external.py", "dicom_external.py", "roi_calibration.py", "roi.py", "inference.py", "metrics.py", "volume.py", "model.py", "settings.py")})


def evaluate_external(model_dir, frozen, manifest, output, scratch, device="cuda", batch_size=4, max_hours=3):
    output, scratch, model_dir = Path(output), Path(scratch), Path(model_dir)
    settings = validate_candidate(model_dir, frozen)
    require(manifest["identity"] == object_hash({k:v for k,v in manifest.items() if k != "identity"}), "External manifest changed")
    protocol = {"external_manifest_identity": manifest["identity"], "cohort_identity": manifest["cohort_identity"],
        "candidate": frozen, "v1_control": {"checkpoint_sha256": EXPECTED_LOCATOR, "tumor_threshold": .35,
            "tta": False, "min_tumor_mm3": 0}, "implementation_identity": code_identity(),
        "selection": "None: frozen V2 candidate and historical frozen V1 control only; retain all results",
        "reporting": "Mean positive-patient Dice, lesion precision/recall/F1, size strata, FP per patient, patient bootstrap intervals and paired patient Dice difference",
        "aspirations": {"liver_dice": .95, "tumor_dice": .70, "small_lesion_recall": .60, "fp_per_patient": 4},
        "batch_size": batch_size, "no_tuning_or_training": True}
    protocol["package_versions"] = package_versions()
    identity = object_hash(protocol)
    lock = output / "external_test_lock.json"
    if lock.exists():
        require(object_hash(json_read(lock)) == identity, "Frozen external model/cohort/code changed; do not resume a different experiment")
    json_write(lock, protocol)  # Before any model prediction or metric is opened.
    json_write(output / "frozen_candidate.json", frozen)
    runtime = json_read(output / "runtime_external_paths.json")
    control = scratch / "v1_control"
    control.mkdir(parents=True, exist_ok=True)
    if (control / "best.pt").exists():
        require(sha256_file(control / "best.pt") == EXPECTED_LOCATOR, "Existing V1 control differs")
    else:
        shutil.copy2(model_dir / "stage1.pt", control / "best.pt")
    json_write(control / "inference_config.json", {"checkpoint_sha256": EXPECTED_LOCATOR,
        "tumor_threshold": .35, "tta": False, "min_tumor_mm3": 0})
    rows = {"v1_control": [], "candidate": []}
    started = time.monotonic()
    deadline = started + max_hours * 3600
    for case in manifest["cases"]:
        cid = case["id"]
        paths = runtime[cid]
        require(sha256_file(paths["image"]) == case["image_sha256"] and sha256_file(paths["label"]) == case["label_sha256"], "Converted external source changed")
        for arm, checkpoint in (("v1_control", control / "best.pt"), ("candidate", model_dir / "best.pt")):
            check_deadline(deadline)
            metrics_path = output / arm / "cases" / f"{cid}.json"
            prediction_dir = output / arm / "patients" / cid
            if metrics_path.exists():
                row = json_read(metrics_path)
                require(row["protocol_identity"] == identity and row["id"] == cid
                    and sha256_file(prediction_dir / "segmentation.nii.gz") == row["prediction_sha256"], "Completed external result identity mismatch")
            else:
                pred, volume, report = predict_file(checkpoint, paths["image"], prediction_dir,
                    device=device, batch_size=batch_size)
                true = load_label(paths["label"], volume)
                row = {"id": cid, **case_metrics(pred, true, case["spacing"], lesion_details=True),
                    "protocol_identity": identity, "prediction_sha256": sha256_file(prediction_dir / "segmentation.nii.gz")}
                write_diagnostic(volume.image, true, pred, case["spacing"], output / arm / "diagnostics" / f"{cid}.png")
                json_write(metrics_path, row)
                del pred, volume, true
            rows[arm].append(row)
            print(f"External {arm} {cid}: tumor Dice={row['tumor']['dice']}, FP={row['lesions']['false_positives']}", flush=True)
        json_write(output / "progress.json", {"status": "scoring_fixed_external_cohort", "completed_patients": len(rows["candidate"]),
            "eligible_patients": len(manifest["cases"]), "elapsed_seconds": time.monotonic() - started})
    require(all(len(v) == len(manifest["cases"]) for v in rows.values()), "Partial external cohort cannot produce a final summary")
    summaries = {arm: summarize(values) for arm, values in rows.items()}
    for arm, summary in summaries.items():
        json_write(output / arm / "summary.json", summary)
    deltas = np.array([b["tumor"]["dice"] - a["tumor"]["dice"] for a,b in zip(rows["v1_control"], rows["candidate"]) if b["tumor"]["true_voxels"] > 0])
    rng = np.random.default_rng(20261130)
    interval = np.percentile(rng.choice(deltas, size=(20000, len(deltas)), replace=True).mean(1), [2.5, 97.5]).tolist() if len(deltas) else None
    result = {"protocol_identity": identity, "cohort": COLLECTION, "selected_patients": manifest["selected_patients"],
        "evaluated_patients": len(manifest["cases"]), "exclusions": manifest["excluded"],
        "v1_control": summaries["v1_control"], "candidate": summaries["candidate"],
        "paired_patient_tumor_dice_change": {"mean": float(deltas.mean()) if len(deltas) else None, "bootstrap95": interval},
        "status": "Frozen external cohort evaluation completed; no settings selected or changed using these results",
        "scope": "Deterministic single-institution portal-venous CRLM sample; no healthy-negative or HCC generalization claim"}
    candidate_summary = summaries["candidate"]
    small = candidate_summary["size_strata"]["lt10mm"]["sensitivity"]
    result["predeclared_aspiration_checks"] = {
        "liver_dice_at_least_095": candidate_summary["liver_positive_case_dice"]["mean"] >= .95,
        "tumor_dice_at_least_070": candidate_summary["tumor_positive_case_dice"]["mean"] >= .70,
        "small_recall_at_least_060": small >= .60 if small is not None else None,
        "fp_per_patient_at_most_4": candidate_summary["false_positive_lesions_per_patient"] <= 4}
    json_write(output / "external_results.json", result)
    json_write(output / "progress.json", {"status": "completed", "completed_patients": len(manifest["cases"]),
        "eligible_patients": len(manifest["cases"]), "elapsed_seconds": time.monotonic() - started,
        "protocol_identity": identity})
    return result


def package_versions():
    result = {}
    for name in ("torch", "numpy", "scipy", "nibabel", "pydicom", "highdicom", "idc-index", "idc-index-data"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result
