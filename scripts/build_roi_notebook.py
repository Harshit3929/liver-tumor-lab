"""Build the V2 high-resolution liver-ROI fine-tuning job."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
V1_SHA = "3f61878217adc3c03d16e8bdfcb29daca48649eba98afa4b12afd0f7971f7719"
PARENT_ID = "4c67dff6ccd67dd5f84ea981c34a5ccd498aa7c79103cc796b5e2ebda3029f7f"


def build():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT / "liver_tumor").glob("*.py")):
            z.writestr("liver_tumor/" + path.name, path.read_bytes())
        for name in ("test_roi.py", "test_volume.py", "test_resnet_checkpoint.py", "test_run_input.py"):
            z.writestr("tests/" + name, (ROOT / "tests" / name).read_bytes())
    blob = buffer.getvalue()
    cells = []
    def md(value):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": value.splitlines(keepends=True)})
    def code(value):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": value.splitlines(keepends=True)})
    md("""# V2 — high-resolution liver-ROI fine-tuning

**This is a new training experiment, not another threshold search.** V1's tumor test performance missed the target. V2 uses V1 to locate the liver, retains more local detail in a 448-pixel liver crop, balances sampling by lesion instance (including small lesions), and selects checkpoints using detection as well as segmentation.

**Input:** attach either the original `results_kaggle_run_V1.zip`, the completed `1nd run results.zip`, or the corresponding saved notebook output. Both ZIP layouts are supported. For resume, attach a saved V2 run instead. Raw CT input is optional; the 110 training/validation cases are acquired automatically.

**Compute:** use an NVIDIA GPU (the previous run worked on T4), enable Internet, and Save & Run All. TPU cannot execute this CUDA workflow. Preparation and diagnostics take additional time around the training cap; the code budgets the whole job below the session limit.

**Honest evaluation:** all original 21 test patients are excluded from this job. They have already been exposed by V1 evaluation. V2 results here are development results only and cannot be advertised as new independent test accuracy. Better small-lesion performance is a hypothesis to measure, not a promise.
""")
    code('''import time
JOB_STARTED = time.monotonic()
V1_INPUT_RUN = ""   # blank = auto-find original training OR completed evaluation output/ZIP
RESUME_V2_RUN = ""  # optional prior V2 directory/ZIP; detected automatically when attached
SOURCE_ROOT = ""    # optional Task03_Liver root containing imagesTr/ and labelsTr/
CACHE_ROOT = "/kaggle/temp/liver_roi_v2_cache"
OUTPUT_ROOT = "/kaggle/working/liver_roi_v2"
ROI_SIZE = 448
ROI_MARGIN_MM = 20
GATE_MARGIN_MM = 5
BATCH_SIZE = 4
EPOCHS = 40
STEPS_PER_EPOCH = 250
LEARNING_RATE = 8e-5
VAL_EVERY = 4
WORKERS = 2
TRAIN_HOURS = 5.5    # lower this before launch if your GPU quota is smaller
MAX_JOB_HOURS = 10.5
''')
    md("## 1. Install, load the source snapshot, verify GPU and original weights")
    code('''import sys, subprocess, os, io, zipfile, base64, hashlib, shutil, json
from pathlib import Path
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.2,<6", "scipy>=1.10,<2", "Pillow>=10", "tqdm>=4.65", "matplotlib>=3.7,<4", "pytest>=8"])
'''+f'''SOURCE_B64 = {base64.b64encode(blob).decode()!r}
SOURCE_SHA256 = {hashlib.sha256(blob).hexdigest()!r}
EXPECTED_V1_SHA256 = {V1_SHA!r}
EXPECTED_PARENT_ID = {PARENT_ID!r}
'''+'''source = base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
PACKAGE_ROOT = Path("/kaggle/working/liver_roi_v2_source")
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source)) as z:
    z.extractall(PACKAGE_ROOT)
sys.path.insert(0, str(PACKAGE_ROOT))
import torch
assert torch.cuda.is_available(), "Select an NVIDIA GPU accelerator (not CPU/TPU), restart the session, then Run All"
print("GPU:", torch.cuda.get_device_name(0), "VRAM GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
from liver_tumor.utils import json_read, json_write, sha256_file
from liver_tumor.data import open_manifest
from liver_tumor.roi import resolve_roi_resume
from liver_tumor.run_input import resolve_run_input
resume_run = resolve_roi_resume(RESUME_V2_RUN)
if resume_run:
    parent_manifest_path = resume_run / "parent_manifest.json"
    initial_stage1 = resume_run / "stage1.pt"
else:
    v1 = resolve_run_input(V1_INPUT_RUN)
    parent_manifest_path = v1 / "frozen_manifest.json"
    initial_stage1 = v1 / "best.pt"
assert sha256_file(initial_stage1) == EXPECTED_V1_SHA256, "Wrong V1 model: use the verified epoch-44 checkpoint"
parent, _ = open_manifest(parent_manifest_path)
assert parent["identity"] == EXPECTED_PARENT_ID, "Original split changed"
output = Path(OUTPUT_ROOT)
output.mkdir(parents=True, exist_ok=True)
stage1_path = output / "stage1.pt"
if stage1_path.exists():
    assert sha256_file(stage1_path) == EXPECTED_V1_SHA256
else:
    shutil.copy2(initial_stage1, stage1_path)
shutil.copy2(parent_manifest_path, output / "parent_manifest.json")
json_write(output / "source_identity.json", {"embedded_source_sha256": SOURCE_SHA256, "parent_checkpoint_sha256": EXPECTED_V1_SHA256})
if resume_run:
    for name in ("latest.pt", "best.pt", "best_validation.json", "training.jsonl"):
        if (resume_run / name).is_file() and not (output / name).exists():
            shutil.copy2(resume_run / name, output / name)
    for name in ("baseline_validation", "validation_best"):
        if (resume_run / name).is_dir() and not (output / name).exists():
            shutil.copytree(resume_run / name, output / name)
print("Original split:", {k: len(v) for k, v in parent["splits"].items()})
print("Resume:", str(resume_run) if resume_run else "new fine-tuning run")
''')
    md("## 2. Preflight geometry, ROI mapping, ZIP input, and checkpoint architecture checks")
    code('''env = dict(os.environ)
env["PYTHONPATH"] = str(PACKAGE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
subprocess.check_call([sys.executable, "-m", "pytest", "-q", str(PACKAGE_ROOT / "tests")], env=env)
''')
    md("## 3. Acquire training/validation scans only\nThe original 90 train / 20 validation membership is fixed. Test images and labels are neither downloaded nor scored. Source bytes must match V1; no changing split seeds to find easier patients.")
    code('''needed = sorted(set(parent["splits"]["train"]) | set(parent["splits"]["validation"]))
assert not set(needed) & set(parent["splits"]["test"])
if not SOURCE_ROOT:
    candidates = [p.parent for p in Path("/kaggle/input").rglob("imagesTr") if p.is_dir() and (p.parent / "labelsTr").is_dir()]
    if len(candidates) > 1:
        raise ValueError("Multiple raw datasets found; set SOURCE_ROOT explicitly")
    if candidates:
        SOURCE_ROOT = str(candidates[0])
    else:
        from liver_tumor.download import download_msd
        SOURCE_ROOT = str(download_msd("/kaggle/temp/liver_roi_v2_raw", case_ids=needed))
print("Training/validation patients:", len(needed))
''')
    md("## 4. Prepare higher-resolution ROIs\nTraining crops use training liver annotations; sampling perturbs scale/position. Validation crops and the 5 mm safety gate use only predicted liver masks, with enclosed holes filled. All metrics use complete original-grid masks, so lesions missed by the liver stage still count as misses. The saved coverage report is a diagnostic, not an oracle crop correction.")
    code('''from liver_tumor.roi import prepare_roi
roi_manifest_path = prepare_roi(parent_manifest_path, SOURCE_ROOT, stage1_path, CACHE_ROOT, output,
    size=ROI_SIZE, margin_mm=ROI_MARGIN_MM, gate_mm=GATE_MARGIN_MM,
    device="cuda", batch_size=8, resume_run=resume_run)
roi_manifest, _ = open_manifest(roi_manifest_path)
training_cases = [c for c in roi_manifest["cases"] if c["id"] in roi_manifest["splits"]["train"]]
print("Training lesion instances:", sum(len(c["roi_instances"]) for c in training_cases))
print("Training <10mm instances:", sum(o["diameter_mm"] < 10 for c in training_cases for o in c["roi_instances"]))
print("Prepared train/validation caches only. Original exposed test partition remains excluded.")
''')
    md("## 5. Save the development baseline and inspect failure images\nThis is V1 at threshold 0.5, chosen as the predeclared development comparator. V1's published frozen-test configuration remains 0.35 and unchanged. The diagnostic PNGs show reference and prediction on matched slices, with 50 mm zooms for small lesions. Diagnostic slice selection uses references only for display, never model input cropping.")
    code('''from liver_tumor.roi import baseline_report, detection_score
baseline_path = output / "baseline_validation" / "summary.json"
if baseline_path.exists():
    baseline = json_read(baseline_path)
else:
    baseline = baseline_report(roi_manifest_path, output / "baseline_validation")
print("V1 development score:", detection_score(baseline))
print(json.dumps(baseline, indent=2))
print("Baseline failure images:", output / "baseline_validation/diagnostics")
''')
    md("## 6. Check actual 448-pixel GPU forward/backward memory\nThis is a temporary-model correctness/memory pilot on training examples. It does not update the saved V1 weights or measure medical accuracy. If it runs out of memory, lower BATCH_SIZE before starting the fine-tuning cell.")
    code('''from liver_tumor.roi import ROISliceDataset
from liver_tumor.inference import load_checkpoint
from liver_tumor.model import SegmentationLoss
pilot_data = ROISliceDataset(roi_manifest, Path(CACHE_ROOT), BATCH_SIZE, seed=42)
pilot_samples = [pilot_data[i] for i in range(BATCH_SIZE)]
pilot_x = torch.stack([s[0] for s in pilot_samples]).cuda()
pilot_y = torch.stack([s[1] for s in pilot_samples]).cuda()
pilot, pilot_state, _ = load_checkpoint(stage1_path, "cuda")
pilot.train()
pilot_criterion = SegmentationLoss().cuda()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
pilot_started = time.monotonic()
with torch.autocast(device_type="cuda"):
    pilot_loss = pilot_criterion(pilot(pilot_x), pilot_y)
assert torch.isfinite(pilot_loss), "Non-finite pilot loss; inspect the data before training"
pilot_loss.backward()
torch.cuda.synchronize()
pilot_report = {"roi_size": ROI_SIZE, "batch_size": BATCH_SIZE, "loss": float(pilot_loss.detach()),
    "forward_backward_seconds": time.monotonic() - pilot_started,
    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    "medical_accuracy_measured": False}
json_write(output / "gpu_pilot.json", pilot_report)
print(pilot_report)
del pilot, pilot_state, pilot_criterion, pilot_x, pilot_y, pilot_loss, pilot_samples, pilot_data
torch.cuda.empty_cache()
''')
    md("## 7. Fine-tune the V2 model\nInitialize model weights from V1, with a fresh optimizer and lower learning rate. Selection score is fixed before the run: **0.60 tumor Dice + 0.25 lesion F1 + 0.15 sub-10-mm recall**. This penalizes false-positive detection through F1, unlike choosing almost entirely by overlap. The original 21 test patients never participate. The best checkpoint's case reports/images are retained separately from the latest epoch.")
    code('''from liver_tumor.roi import train_roi
remaining = MAX_JOB_HOURS - (time.monotonic() - JOB_STARTED) / 3600 - 0.75
allowed = min(TRAIN_HOURS, remaining)
if allowed < 0.5:
    raise RuntimeError("Too little session time remains. Save outputs and resume the V2 job in a fresh GPU session.")
resume_path = output / "latest.pt" if (output / "latest.pt").exists() else None
train_roi(roi_manifest_path, stage1_path, output, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH,
    batch_size=BATCH_SIZE, lr=LEARNING_RATE, workers=WORKERS, device="cuda", max_hours=allowed,
    resume=str(resume_path) if resume_path else None, val_every=VAL_EVERY)
print((output / "progress.json").read_text())
''')
    md("## 8. Compare measured development results and export\nA candidate passes the declared development gate only if the combined score and small-lesion recall increase, while lesion F1 does not decrease. This is not a claim of independent accuracy. If the gate fails, preserve that outcome; do not label the model an improvement. A new confirmatory cohort is needed before stronger generalization claims.")
    code('''from liver_tumor.roi import export_roi_bundle
comparison = export_roi_bundle(output)
print(json.dumps(comparison, indent=2))
print("Saved result directory:", output)
if comparison.get("has_selected_model"):
    print("Compact inference model transfer:", output / "inference_bundle.zip")
print("Send development_comparison.json, best_validation.json, progress.json, and the validation_best diagnostics first.")
''')
    md("## Save and resume\nSave the complete `liver_roi_v2` output. For inference, the smaller `inference_bundle.zip` contains the paired fine and liver-localization models and settings. Keep both best.pt and stage1.pt together. For training resume, use the **complete** run with latest.pt, stage1.pt, parent_manifest.json, frozen_roi_manifest.json, and coarse_validation/. Attach the previous run directory or ZIP; set RESUME_V2_RUN if autodetection is ambiguous. Keep the same training and preprocessing settings. Raw data/ROI caches may need to be recreated in a new scratch session; saved coarse predictions and hash checks preserve the original crop identity.\n\nCurrent source and ROI settings are versioned in the saved files. Do not switch to a changed source snapshot while resuming, or alter manifest hashes to suppress mismatch checks. This notebook does not run any final/external test.")
    for i, cell in enumerate(cells):
        cell["id"] = f"liver-roi-v2-{i:02d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"}, "language_info": {"name": "python"}}, "cells": cells}
    path = ROOT / "notebooks/kaggle_train_roi_v2.ipynb"
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print("Built", path)
    return path


if __name__ == "__main__":
    build()
