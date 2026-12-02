"""Build a self-contained Kaggle notebook from the current source tree."""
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
    blob = buffer.getvalue()
    encoded = base64.b64encode(blob).decode("ascii")
    cells = []

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(text):
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)})

    markdown("""# Liver Tumor Lab — two-day Kaggle training

**Start here:** create a Kaggle notebook, import this `.ipynb`, select a GPU accelerator, enable Internet, and run the cells in order. The source package is embedded below. This notebook produces real training checkpoints; it contains no trained weights or claimed accuracy.

Use a GPU session. Keep Kaggle's existing matched PyTorch/torchvision versions. The first run can download the 131 paired MSD/LiTS training volumes directly from MONAI's official distribution, using HTTP ranges to skip the unlabeled challenge images. Alternatively attach an unmodified MSD Task03 dataset under `/kaggle/input`.

**Deadline:** the default training budget is seven hours after setup, capped by a 10.5-hour total job budget. Saved files are in `/kaggle/working/liver_run`. Save a run version so outputs survive. Never assume an interactive session preserves output when it expires. Dataset preparation uses scratch storage and can take time; use a prepared dataset in later sessions when available.

## 1. Configuration
Change these values before the first run. Keep training/split values identical when resuming. If ImageNet weights cannot download, explicitly set PRETRAINED=False; compact mode needs no torchvision or weight download. Do not change model types partway through a resume.
""")
    code('''import time
JOB_STARTED = time.monotonic()
SOURCE_ROOT = ""  # e.g. /kaggle/input/my-msd-dataset/Task03_Liver; blank = autodetect or official download
CACHE_ROOT = "/kaggle/temp/liver_cache"
RUN_ROOT = "/kaggle/working/liver_run"
RESUME_RUN_ROOT = ""  # next session: attached prior output directory containing latest.pt AND best.pt
ENCODER = "resnet34"  # "compact" is the lightweight no-download fallback
PRETRAINED = True      # ImageNet initialization only; not a liver-trained checkpoint
IMAGE_SIZE = 320
BATCH_SIZE = 8
EPOCHS = 60
STEPS_PER_EPOCH = 200
TRAIN_HOURS = 7.0
MAX_JOB_HOURS = 10.5
WORKERS = 2
SEED = 42
RUN_FINAL_TEST = False  # Leave False until model/threshold selection is finished
TUMOR_THRESHOLD = 0.5
USE_TTA = False
''')
    markdown("## 2. Install imaging dependencies and unpack the exact source snapshot")
    code('''import sys, subprocess, pathlib, zipfile, io, base64, hashlib, os
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nibabel>=5.2,<6", "scipy>=1.10,<2", "Pillow>=10", "tqdm>=4.65"])
'''+f'''SOURCE_B64 = {encoded!r}
SOURCE_SHA256 = {hashlib.sha256(blob).hexdigest()!r}
'''+'''source = base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source).hexdigest() == SOURCE_SHA256
PACKAGE_ROOT = pathlib.Path("/kaggle/working/liver_source")
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source)) as archive:
    archive.extractall(PACKAGE_ROOT)
sys.path.insert(0, str(PACKAGE_ROOT))
import torch, numpy as np
print("PyTorch:", torch.__version__)
assert torch.cuda.is_available(), "Enable a Kaggle GPU accelerator before spending time on acquisition/preparation."
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM GiB:", torch.cuda.get_device_properties(0).total_memory / 2**30)
if ENCODER == "resnet34":
    import torchvision
    print("torchvision:", torchvision.__version__)
    from torchvision.models import resnet34
    # Import check before downloads, so a mismatched environment fails early.
import shutil
print("Scratch free GiB:", shutil.disk_usage("/kaggle").free / 2**30)
''')
    markdown("## 3. Learning and checkpoint smoke check\nThis uses synthetic shapes only. Its loss is not a medical accuracy result.")
    code('''from liver_tumor.smoke import smoke
old_threads = torch.get_num_threads()
smoke("/kaggle/working/synthetic_smoke", steps=25)
torch.set_num_threads(old_threads)
''')
    markdown("## 4. Locate or acquire the primary dataset\nFor an attached dataset, point SOURCE_ROOT at exactly one Task03_Liver directory. The current release requires standard `imagesTr/` and `labelsTr/` NIfTI layout; PNG collections and original LiTS filenames need explicit conversion first. Default acquisition fetches all 131 labeled patients; no test masks are fabricated.")
    code('''from pathlib import Path
from liver_tumor.download import download_msd
if not SOURCE_ROOT:
    candidates = [p.parent for p in Path("/kaggle/input").rglob("imagesTr") if p.is_dir() and (p.parent / "labelsTr").is_dir()]
    if len(candidates) > 1:
        raise ValueError(f"Multiple datasets found; choose SOURCE_ROOT explicitly: {candidates}")
    SOURCE_ROOT = str(candidates[0]) if candidates else str(download_msd("/kaggle/temp/liver_raw"))
assert (Path(SOURCE_ROOT) / "imagesTr").is_dir()
print("Dataset:", SOURCE_ROOT)
''')
    markdown("## 5. Verify CTs, prepare caches, freeze patient splits\nThe cache is float16 CT plus uint8 labels. Raw geometry is checked before resizing; evaluation restores the original scan grid. Preparation is restartable per case. Caches are scratch data; the frozen manifest is copied into saved output for traceability.")
    code('''from liver_tumor.data import prepare, open_manifest
from liver_tumor.utils import json_write
manifest_path = prepare(SOURCE_ROOT, CACHE_ROOT, size=IMAGE_SIZE, seed=SEED)
manifest, cache_root = open_manifest(manifest_path)
run = Path(RUN_ROOT)
run.mkdir(parents=True, exist_ok=True)
if RESUME_RUN_ROOT:
    prior = Path(RESUME_RUN_ROOT)
    if not (prior / "latest.pt").is_file():
        raise FileNotFoundError("Prior output must contain latest.pt")
    for filename in ["latest.pt", "best.pt", "best_validation.json", "training.jsonl", "final_test_lock.json"]:
        if (prior / filename).exists() and not (run / filename).exists():
            shutil.copy2(prior / filename, run / filename)
shutil.copy2(manifest_path, run / "frozen_manifest.json")
json_write(run / "source_identity.json", {"embedded_source_sha256": SOURCE_SHA256})
print({key: len(value) for key, value in manifest["splits"].items()})
assert len(manifest["cases"]) == 131, "This delivery protocol expects all 131 labeled cases. Inspect dataset/QC before changing this requirement."
print("Setup elapsed hours:", (time.monotonic() - JOB_STARTED) / 3600)
''')
    markdown("## 6. Train today, save the best full-volume validation checkpoint\nNo test patients participate. The primary checkpoint score is positive-case tumor Dice + 0.1 × liver Dice. Epoch count is a maximum; the wall-clock budget can end the run earlier. latest.pt resumes optimizer/RNG state; best.pt is the selected inference model. The saved progress file distinguishes a completed schedule from a timed-out run.")
    code('''from liver_tumor.train import train
remaining_hours = MAX_JOB_HOURS - (time.monotonic() - JOB_STARTED) / 3600 - 0.5
allowed_hours = min(TRAIN_HOURS, remaining_hours)
if allowed_hours < 0.5:
    raise RuntimeError("Too little session time remains. Save acquisition/prepare results if possible and resume in a new session.")
resume_path = str(run / "latest.pt") if (run / "latest.pt").exists() else None
train(manifest_path, run, encoder=ENCODER, pretrained=PRETRAINED, epochs=EPOCHS,
      steps_per_epoch=STEPS_PER_EPOCH, batch_size=BATCH_SIZE, seed=SEED,
      max_hours=allowed_hours, workers=WORKERS, device="cuda", resume=resume_path)
print((run / "progress.json").read_text())
''')
    markdown("## 7. Inspect the saved development report\nThis reads the completed validation report already produced during training; it does not spend a second full inference pass or open the test set. If there is no selected checkpoint, resume training until a complete validation cohort finishes.")
    code('''import json
if not (run / "best.pt").exists():
    print("No complete validation-selected checkpoint yet. latest.pt is resumable; continue in the next session.")
else:
    best = json.loads((run / "best_validation.json").read_text())
    print(json.dumps(best, indent=2))
    print("Saved artifacts:", [p.name for p in run.iterdir()])
''')
    markdown("## 8. Final test — only after the pipeline is locked\nLeave RUN_FINAL_TEST=False today while selecting the model. Tomorrow, use the chosen best.pt and frozen settings, then set the flag and run this cell once. Record scores regardless of whether they meet the target. A lock file prevents silently changing checkpoint/threshold in the same final experiment. If time is too short, preserve outputs and perform this step in a new GPU session.")
    code('''if RUN_FINAL_TEST:
    from liver_tumor.inference import evaluate
    if not (run / "best.pt").exists():
        raise FileNotFoundError("No validation-selected best.pt exists")
    summary = evaluate(run / "best.pt", manifest_path, run / "final_test", split="test",
                       device="cuda", batch_size=BATCH_SIZE, tumor_threshold=TUMOR_THRESHOLD,
                       tta=USE_TTA, final_test=True, save_predictions=True)
    print(json.dumps(summary, indent=2))
else:
    print("Test remains sealed. Download/save the run outputs first.")
''')
    markdown("## 9. Save outputs and continue locally\nUse Kaggle **Save Version / Save & Run All** when starting the unattended run so its outputs persist. Download the whole liver_run output directory; retain latest.pt AND best.pt for resume. The frozen manifest is metadata, not a copy of the raw data/cache. For a later session, attach the same raw dataset and prior run output, then set RESUME_RUN_ROOT. Source file paths and preprocessing/split identities must remain consistent.\n\nSend back **progress.json**, **best_validation.json** (if present), and the last error/output if anything fails. For the local viewer, place best.pt under runs/kaggle/ and launch Streamlit using the repository README.\n\nDataset: [MSD](https://medicaldecathlon.com/) / [MONAI distribution](https://monai.readthedocs.io/en/0.8.0/_modules/monai/apps/datasets.html), CC BY-SA 4.0. Architecture: a 2.5D attention U-Net, optionally using a torchvision ImageNet ResNet34 encoder. This is a budgeted implementation inspired by the paper, not a completed reproduction of its proposed 3D cascade.")
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, cell in enumerate(cells):
        cell["id"] = f"liver-lab-{i:02d}"
    output = ROOT / "notebooks" / "kaggle_train.ipynb"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"Built {output}; {len(blob)} embedded source bytes; SHA256 {hashlib.sha256(blob).hexdigest()}")
    return output


if __name__ == "__main__":
    build()
