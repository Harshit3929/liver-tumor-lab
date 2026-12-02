"""Build the bounded validation-only V2 false-positive calibration notebook."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "liver_tumor").glob("*.py")):
            archive.writestr("liver_tumor/" + path.name, path.read_bytes())
        for name in ("test_roi_calibration.py", "test_roi.py", "test_settings.py", "test_volume.py", "test_resnet_checkpoint.py"):
            archive.writestr("tests/" + name, (ROOT / "tests" / name).read_bytes())
    blob = buffer.getvalue()
    cells = []
    def md(value):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": value.splitlines(keepends=True)})
    def code(value):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": value.splitlines(keepends=True)})

    md("""# V2: reduce false positives while protecting small-lesion detections

**No retraining and no test-set scoring.** V2 epoch 32 detected 22/35 small validation lesions, but generated 7.80 false-positive components per patient. This job compares six fixed confidence settings on the **same 20 validation patients only**. It cannot establish independent accuracy.

**Input:** attach the complete `results_of_v2.zip` (or the complete saved V2 notebook output). Leave INPUT_RUN blank. The compact `inference_bundle.zip` is insufficient because exact saved locator masks and best-checkpoint patient reports are needed. No separate raw dataset attachment is required.

**Compute:** select an NVIDIA GPU, enable Internet, then Save & Run All. Do not use TPU. Only the 20 validation CT/annotation pairs are downloaded; scratch probabilities are reused across all six candidates. Training weights stay fixed.

**Predeclared search:** tumor voxel threshold 0.50/0.60, each with a component seed requirement disabled/0.80/0.90. A component survives when it contains a sufficiently confident voxel inside the predicted liver gate. There is no minimum-volume deletion. Strong single-voxel lesions remain eligible; this is still a measured tradeoff, not a promise.

**Acceptance guards:** retain at least 21 of V2's original 22 detected small reference lesions, and at least 110 of its original 114 detected reference lesions overall; tumor Dice may fall by at most 0.02; lesion F1 cannot decrease; false positives must decrease by at least 25% (to <=5.85/patient). Among passing candidates, select the lowest FP/patient, then highest F1, then highest Dice. Exact ties retain declared order. The stronger target is <=4 FP/patient. If no candidate passes, keep original V2 settings and report the failure.

Full native-grid masks, case reports, exact lost-reference-lesion IDs, and display diagnostics are saved. Baseline masks/metrics must reproduce V2 before any candidate can be selected.
""")
    code('''import time
JOB_STARTED = time.monotonic()
INPUT_RUN = ""  # blank = automatically locate complete results_of_v2.zip/saved output
SOURCE_ROOT = ""  # optional original Task03_Liver root with imagesTr/ and labelsTr/
CACHE_ROOT = "/kaggle/temp/liver_roi_v2_fp_cache"
OUTPUT_ROOT = "/kaggle/working/liver_roi_v2_fp"
BATCH_SIZE = 4
MAX_CALIBRATION_HOURS = 3.0  # includes the grid and selected-mask export; no training
MAX_JOB_HOURS = 5.0          # conservative bounded job budget including setup
''')
    md("## 1. Install the imaging dependencies and verify the V2 input\nKaggle's installed torch/torchvision pair is retained. The new source includes the confidence filter and its matching viewer/CLI inference support. The original training notebook/source and model weights remain unchanged.")
    code('''import sys, subprocess, io, zipfile, base64, hashlib, shutil, os, json
from pathlib import Path
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.2,<6", "scipy>=1.10,<2", "Pillow>=10", "tqdm>=4.65", "matplotlib>=3.7,<4", "pytest>=8"])
'''+f'''SOURCE_B64 = {base64.b64encode(blob).decode()!r}
SOURCE_SHA256 = {hashlib.sha256(blob).hexdigest()!r}
'''+'''source = base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
PACKAGE_ROOT = Path("/kaggle/working/liver_roi_v2_fp_source")
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source)) as archive:
    archive.extractall(PACKAGE_ROOT)
sys.path.insert(0, str(PACKAGE_ROOT))
import torch
assert torch.cuda.is_available(), "Enable an NVIDIA GPU (not TPU/CPU), restart the session, then Run All"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
print("GPU:", torch.cuda.get_device_name(0))
from liver_tumor.roi_calibration import resolve_v2_input, validate_run, GRID, GUARDS
from liver_tumor.utils import json_read, json_write, sha256_file
input_run = resolve_v2_input(INPUT_RUN)
manifest, original_v2_summary = validate_run(input_run)
output = Path(OUTPUT_ROOT)
output.mkdir(parents=True, exist_ok=True)
json_write(output / "source_identity.json", {"calibration_source_sha256": SOURCE_SHA256,
    "checkpoint_sha256": sha256_file(input_run / "best.pt"),
    "manifest_identity": manifest["identity"]})
shutil.copy2(input_run / "best_validation.json", output / "original_v2_best_validation.json")
print("Resolved complete V2 run:", input_run)
print("Declared settings:", GRID)
print("Declared acceptance guards:", GUARDS)
print("Original small-lesion baseline:", original_v2_summary["size_strata"]["lt10mm"])
''')
    md("## 2. Check native-grid mapping, confidence gating, lesion-identity retention, geometry, and complete workflow control\nThe synthetic integration check exercises selection/export/resume. Its toy scores do not measure medical performance. Geometry/backbone checks run after dependencies are installed.")
    code('''env = dict(os.environ)
env["PYTHONPATH"] = str(PACKAGE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
subprocess.check_call([sys.executable, "-m", "pytest", "-q", str(PACKAGE_ROOT / "tests")], env=env)
''')
    md("## 3. Acquire only the original 20 validation patients\nReference annotations are used for metrics and display. Input ROIs/gates come from the frozen V1 locator predictions saved by V2, never from validation references. The 90 training and 21 exposed test patients are excluded.")
    code('''needed = sorted(manifest["splits"]["validation"])
assert len(needed) == 20
assert not set(needed) & (set(manifest["splits"]["train"]) | set(manifest["splits"]["test"]))
if not SOURCE_ROOT:
    candidates = [p.parent for p in Path("/kaggle/input").rglob("imagesTr")
                  if p.is_dir() and (p.parent / "labelsTr").is_dir()]
    if len(candidates) > 1:
        raise ValueError("Set SOURCE_ROOT explicitly; multiple raw datasets are attached")
    if candidates:
        SOURCE_ROOT = str(candidates[0])
    else:
        from liver_tumor.download import download_msd
        SOURCE_ROOT = str(download_msd("/kaggle/temp/liver_roi_v2_fp_raw", case_ids=needed))
print("Validation patients:", len(needed))
''')
    md("## 4. Reproduce V2, compare the fixed grid, and export the chosen candidate\nThe original 0.50/no-seed prediction must reproduce all saved V2 best-checkpoint patient metrics. ROI images/gates and original source files are checked by SHA-256. All settings share the same float32 probability fields; references do not affect them. No partial cohort can select settings. A timed-out run retains per-case work; rerun the cell in the same session. A fresh scratch session will need to reacquire inputs/recompute probabilities. Keep this notebook's exact source/settings for continuation.")
    code('''from liver_tumor.roi_calibration import calibrate_v2
remaining = MAX_JOB_HOURS - (time.monotonic() - JOB_STARTED) / 3600 - .25
allowed = min(MAX_CALIBRATION_HOURS, remaining)
if allowed < .5:
    raise RuntimeError("Insufficient remaining job budget. Preserve outputs and use a fresh GPU session.")
selection = calibrate_v2(input_run, SOURCE_ROOT, output, CACHE_ROOT,
    device="cuda", batch_size=BATCH_SIZE, max_hours=allowed)
print("Outcome:", selection["status"])
print("Passes FP-reduction gate:", selection["passes_fp_reduction_gate"])
for candidate in selection["candidates"]:
    summary = candidate["summary"]
    print({"threshold": candidate["tumor_threshold"], "seed": candidate["component_seed_threshold"],
        "tumor_dice": summary["tumor_positive_case_dice"]["mean"],
        "small_detected": summary["size_strata"]["lt10mm"]["detected"],
        "false_positives_per_patient": summary["false_positive_lesions_per_patient"],
        "lesion_f1": summary["lesion_f1"], "guard": candidate["guard"]})
print("Selected:", selection["selected"]["name"])
print("Progress:", json_read(output / "progress.json"))
''')
    md("## 5. Save the complete output and return it for review\nDownload the complete `liver_roi_v2_fp` output ZIP and place it in the project. Important artifacts: `selection.json`, `protocol.json`, `progress.json`, `selected/cases`, `selected/predictions`, `selected/diagnostics`, and `baseline/predictions`. The compact `inference_bundle.zip` contains the paired models and selected settings but is not the full review artifact. Keep best.pt, stage1.pt, and inference_config.json together for inference.\n\nThe local viewer/CLI source must support the saved component seed threshold; this notebook embeds the updated implementation. Original V2 settings remain available separately. This job does not measure independent performance or score the exposed original test cohort. If no candidate passes, report that outcome and retain original V2 rather than presenting a failed search as an improvement.")
    code('''print("Download complete output directory:", output)
print("Summary files:", output / "selection.json", output / "progress.json")
print("Complete selected native-grid masks:", output / "selected/predictions")
print("Compact paired-model transfer:", output / "inference_bundle.zip")
''')
    for i, cell in enumerate(cells):
        cell["id"] = f"liver-roi-fp-{i:02d}"
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
        "language_info": {"name": "python"}}, "cells": cells}
    path = ROOT / "notebooks/kaggle_calibrate_roi_v2.ipynb"
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print("Built", path)
    return path


if __name__ == "__main__":
    build()
