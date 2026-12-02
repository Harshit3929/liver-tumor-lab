"""Create the short follow-up job from the verified V1 checkpoint."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BEST_SHA256 = "3f61878217adc3c03d16e8bdfcb29daca48649eba98afa4b12afd0f7971f7719"
EXPECTED_MANIFEST = "4c67dff6ccd67dd5f84ea981c34a5ccd498aa7c79103cc796b5e2ebda3029f7f"


def build():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "liver_tumor").glob("*.py")):
            z.writestr("liver_tumor/" + p.name, p.read_bytes())
        z.writestr("tests/test_volume.py", (ROOT / "tests/test_volume.py").read_bytes())
        z.writestr("tests/test_resnet_checkpoint.py", (ROOT / "tests/test_resnet_checkpoint.py").read_bytes())
    blob = buffer.getvalue()
    cells = []
    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})
    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(keepends=True)})
    md("""# Liver Tumor Lab: V1 validation selection and final test

**This job performs no training.** Attach the previous training notebook's saved **Output**, or a dataset containing **results_kaggle_run_V1.zip**, as an input. ZIP inputs are detected and extracted automatically. Import this notebook, enable GPU and Internet, then Save & Run All. Unlike the first run, this notebook needs the saved output containing `liver_run/best.pt` and `frozen_manifest.json`. No raw dataset input is required; it can acquire the 41 validation/test scans automatically.

The verified V1 selected epoch 44: liver Dice 0.9527, tumor Dice 0.6952 on validation. Its 21 test patients have not been evaluated. This job compares a predeclared four-setting validation grid (threshold 0.50/0.35, with/without horizontal flip averaging), freezes the choice, then evaluates the test set once. Original V1 weights and patient split are checked by hash.

These validation comparisons cannot prove external generalization or fix the known small-lesion limitation. Test scores must be retained regardless of whether they meet project aspirations.
""")
    code('''INPUT_RUN = ""  # blank = autodetect; or set a full path to the attached run directory OR results_kaggle_run_V1.zip
SOURCE_ROOT = ""  # optional Task03_Liver raw dataset; otherwise fetch only validation/test cases
CACHE_ROOT = "/kaggle/temp/liver_eval_cache"
OUTPUT_ROOT = "/kaggle/working/liver_evaluation_v1"
BATCH_SIZE = 8
RUN_FINAL_TEST = True  # validation choice is frozen automatically before the test is opened
''')
    md("## 1. Install, unpack, and verify the original model")
    code('''import sys, subprocess, pathlib, io, zipfile, base64, hashlib, shutil, json, os
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.2,<6", "scipy>=1.10,<2", "Pillow>=10", "tqdm>=4.65", "pytest>=8"])
'''+f'''SOURCE_B64 = {base64.b64encode(blob).decode()!r}
SOURCE_SHA256 = {hashlib.sha256(blob).hexdigest()!r}
EXPECTED_BEST_SHA256 = {EXPECTED_BEST_SHA256!r}
EXPECTED_MANIFEST = {EXPECTED_MANIFEST!r}
'''+'''source = base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
PACKAGE_ROOT = pathlib.Path("/kaggle/working/liver_eval_source")
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source)) as z:
    z.extractall(PACKAGE_ROOT)
sys.path.insert(0, str(PACKAGE_ROOT))
from pathlib import Path
import torch
assert torch.cuda.is_available(), "Enable GPU before acquisition/preparation"
print("GPU:", torch.cuda.get_device_name(0))
from liver_tumor.utils import sha256_file, json_read, json_write
from liver_tumor.data import open_manifest
from liver_tumor.run_input import resolve_run_input
input_run = resolve_run_input(INPUT_RUN)
print("Resolved saved run:", input_run)
assert sha256_file(input_run / "best.pt") == EXPECTED_BEST_SHA256, "Wrong best.pt; this job is for verified V1 epoch 44"
manifest, _ = open_manifest(input_run / "frozen_manifest.json")
assert manifest["identity"] == EXPECTED_MANIFEST
output = Path(OUTPUT_ROOT)
(output / "model").mkdir(parents=True, exist_ok=True)
checkpoint = output / "model" / "best.pt"
if checkpoint.exists():
    assert sha256_file(checkpoint) == EXPECTED_BEST_SHA256
else:
    shutil.copy2(input_run / "best.pt", checkpoint)
shutil.copy2(input_run / "frozen_manifest.json", output / "frozen_manifest.json")
json_write(output / "source_identity.json", {"evaluation_source_sha256": SOURCE_SHA256, "original_best_sha256": EXPECTED_BEST_SHA256})
print("Verified V1 weights and immutable 90/20/21 patient split")
''')
    md("## 2. NIfTI orientation/export checks before real data\nThese tests validate geometry handling with generated files; they do not measure medical accuracy.")
    code('''env = dict(os.environ)
env["PYTHONPATH"] = str(PACKAGE_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
subprocess.check_call([sys.executable, "-m", "pytest", "-q", str(PACKAGE_ROOT / "tests/test_volume.py"), str(PACKAGE_ROOT / "tests/test_resnet_checkpoint.py")], env=env)
''')
    md("## 3. Acquire only the 20 validation and 21 untouched test scans\nPatient membership and raw file hashes come from the original frozen manifest. The training split is not downloaded or reassigned.")
    code('''needed_ids = sorted(set(manifest["splits"]["validation"]) | set(manifest["splits"]["test"]))
if not SOURCE_ROOT:
    raw_matches = [p.parent for p in Path("/kaggle/input").rglob("imagesTr") if p.is_dir() and (p.parent / "labelsTr").is_dir()]
    if len(raw_matches) > 1:
        raise ValueError("Choose SOURCE_ROOT explicitly; multiple raw dataset roots found")
    if raw_matches:
        SOURCE_ROOT = str(raw_matches[0])
    else:
        from liver_tumor.download import download_msd
        SOURCE_ROOT = str(download_msd("/kaggle/temp/liver_eval_raw", case_ids=needed_ids))
from liver_tumor.data import prepare_evaluation_cache
eval_manifest_path = prepare_evaluation_cache(input_run / "frozen_manifest.json", SOURCE_ROOT, CACHE_ROOT)
print("Verified evaluation patients:", len(needed_ids))
''')
    md("## 4. Validation-only comparison and freeze\nThe fixed score remains tumor Dice + 0.1 × liver Dice. Report lesion detection and false positives alongside Dice; lowering a threshold can trade precision for recall. No small components are deleted. Exact score ties retain the first, simpler configuration. Settings are saved before any test inference.")
    code('''from liver_tumor.calibration import calibrate
selection = calibrate(checkpoint, eval_manifest_path, output / "calibration", source_root=SOURCE_ROOT,
                      device="cuda", batch_size=BATCH_SIZE, thresholds=(0.5, 0.35), tta_modes=(False, True))
for candidate in selection["candidates"]:
    summary = candidate["summary"]
    print({"tta": candidate["tta"], "threshold": candidate["tumor_threshold"],
           "tumor_dice": summary["tumor_positive_case_dice"]["mean"],
           "liver_dice": summary["liver_positive_case_dice"]["mean"],
           "lesion_sensitivity": summary["lesion_sensitivity"],
           "false_positives_per_patient": summary["false_positive_lesions_per_patient"]})
chosen = selection["selected"]
json_write(output / "model" / "inference_config.json", {"checkpoint_sha256": EXPECTED_BEST_SHA256,
    "manifest_identity": EXPECTED_MANIFEST, "tumor_threshold": chosen["tumor_threshold"],
    "tta": chosen["tta"], "min_tumor_mm3": 0, "calibration_identity": selection["calibration_identity"]})
print("FROZEN CHOICE:", {k: chosen[k] for k in ["tta", "tumor_threshold", "score"]})
''')
    md("## 5. Final internal test\nThe 21-patient test is scored using only the frozen validation choice. Do not alter parameters based on this report and still call it untouched testing. Surface metrics are left off to keep the run short; full case overlap, lesion detection, volume error, predictions, and intervals are saved.")
    code('''if RUN_FINAL_TEST:
    from liver_tumor.inference import evaluate
    test_dir = output / "final_test"
    if (test_dir / "summary.json").exists():
        summary = json_read(test_dir / "summary.json")
        print("Reusing already completed frozen test report")
    else:
        summary = evaluate(checkpoint, eval_manifest_path, test_dir, split="test", device="cuda",
            batch_size=BATCH_SIZE, tumor_threshold=chosen["tumor_threshold"], tta=chosen["tta"],
            final_test=True, save_predictions=True, source_root=SOURCE_ROOT)
    print(json.dumps(summary, indent=2))
else:
    print("Validation selection saved; final test remains sealed")
''')
    md("## 6. Download the result\nSave the complete `liver_evaluation_v1` output and send it back as a ZIP. The important files are `calibration/selection.json`, `final_test/summary.json`, `final_test/case_metrics.csv`, the individual case reports/predictions, and the frozen protocol/manifest. This output also contains a copy of the original best.pt. It can be omitted from a smaller transfer because the original checkpoint is already verified locally.\n\nNo retraining was performed. A good liver score does not establish reliable small-tumor detection; inspect the size-stratified test sensitivity and false positives.")
    notebook = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "cells": cells}
    for i, cell in enumerate(cells):
        cell["id"] = f"liver-eval-v1-{i:02d}"
    path = ROOT / "notebooks/kaggle_evaluate_v1.ipynb"
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print("Built", path)
    return path


if __name__ == "__main__":
    build()
