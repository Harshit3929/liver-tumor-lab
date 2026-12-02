"""Build the frozen, externally sourced CRLM evaluation job."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def build():
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as z:
        for path in sorted((ROOT/"liver_tumor").glob("*.py")):
            z.writestr("liver_tumor/"+path.name,path.read_bytes())
        for name in ("test_external.py","test_dicom_roundtrip.py","test_volume.py","test_resnet_checkpoint.py",
                     "test_roi_calibration.py","test_roi.py","test_settings.py"):
            z.writestr("tests/"+name,(ROOT/"tests"/name).read_bytes())
    blob=buffer.getvalue()
    frozen=json.loads((ROOT/"docs/results/V2_FP/frozen_candidate.json").read_text(encoding="utf-8"))
    parent=json.loads((ROOT/"runs/results_kaggle_run_V1/liver_run/frozen_manifest.json").read_text(encoding="utf-8"))
    fingerprints=sorted(c["voxel_sha256"] for c in parent["cases"])
    cells=[]
    def md(value):cells.append({"cell_type":"markdown","metadata":{},"source":value.splitlines(keepends=True)})
    def code(value):cells.append({"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":value.splitlines(keepends=True)})
    md("""# Frozen V2 external evaluation: TCIA colorectal liver metastases

**This is external evaluation, not more training or threshold selection.** Use a new notebook/fresh kernel. Attach **results_config_v2.zip**, or its **selected inference_bundle.zip**. The original results_of_v2.zip is not the selected calibrated model input. Enable an NVIDIA GPU and Internet, then Save & Run All.

The candidate stays fixed at V2 epoch 32, voxel threshold 0.50, component seed 0.90, no flip averaging, no size deletion. Historical V1 is a fixed control at threshold 0.35. Both are scored on the same external patients. No settings change after external results are opened.

**Cohort:** 30 deterministically sampled patients from the original [TCIA Colorectal-Liver-Metastases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) release, acquired through NCI Imaging Data Commons. Use only original expert CT/DICOM-SEG data; automatic analysis-result annotations are excluded. The cohort was collected at MSKCC, outside the published LiTS contributor sites. Exact canonical image hashes are compared with all 131 development-source scans; this is not an exhaustive cross-format near-duplicate proof.

Patient IDs/series are frozen from metadata before downloading pixels. CT/SEG source UIDs and physical geometry are checked before inference. No patient is replaced after a QC exclusion, and at least 80% of the selected sample must pass QC before any model score is opened. Transport failures stop the job rather than becoming exclusions. Both good and poor model outcomes must be retained.

This is a limited, single-institution metastatic/portal-venous sample, not the entire 197-patient collection or a clinical validation study. Return reference masks as well as predictions for independent local rescoring. Accuracy on this new cohort is unknown.
""")
    code('''import time
JOB_STARTED=time.monotonic()
INPUT_RUN=""  # auto-detect results_config_v2.zip or its selected inference_bundle.zip
RESUME_OUTPUT=""  # optional previous external output directory/ZIP; auto-found when attached
CASE_LIMIT=30  # fixed before metadata/pixels; do not change after cohort lock
RAW_ROOT="/kaggle/temp/crlm_external_raw"
CACHE_ROOT="/kaggle/temp/crlm_external_converted"
OUTPUT_ROOT="/kaggle/working/liver_external_crlm_v2"
BATCH_SIZE=4
MAX_JOB_HOURS=6.0
MAX_INFERENCE_HOURS=3.0
MAX_DOWNLOAD_GIB=6
assert 20 <= CASE_LIMIT <= 197
''')
    md("## 1. Install DICOM support, load the source, and verify the frozen model\nThe IDC/highdicom versions were checked against their official documentation and package releases. Preserve Kaggle's matched torch/torchvision pair. New optional DICOM dependencies are installed here; their live download/conversion cannot be exercised in the network-restricted local workspace.")
    code('''import sys,subprocess,io,zipfile,base64,hashlib,json,os,shutil
from pathlib import Path
subprocess.check_call([sys.executable,"-m","pip","install","-q",
    "nibabel>=5.2,<6","scipy>=1.10,<2","Pillow>=10","tqdm>=4.65","matplotlib>=3.7,<4","pytest>=8",
    "pydicom>=3.0,<4","highdicom==0.29.0","idc-index==0.13.5",
    "pylibjpeg>=2,<3","pylibjpeg-libjpeg>=2,<3","pylibjpeg-openjpeg>=2,<3"])
'''+f'''SOURCE_B64={base64.b64encode(blob).decode()!r}
SOURCE_SHA256={hashlib.sha256(blob).hexdigest()!r}
FROZEN=json.loads({json.dumps(frozen)!r})
KNOWN_VOXEL_HASHES=set(json.loads({json.dumps(fingerprints)!r}))
'''+'''source=base64.b64decode(SOURCE_B64)
assert hashlib.sha256(source).hexdigest()==SOURCE_SHA256
PACKAGE_ROOT=Path("/kaggle/working/liver_external_crlm_source")
PACKAGE_ROOT.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(io.BytesIO(source)) as z:z.extractall(PACKAGE_ROOT)
sys.path.insert(0,str(PACKAGE_ROOT))
import torch
assert torch.cuda.is_available(),"Enable NVIDIA GPU (not CPU/TPU), restart the session, then Run All"
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
print("GPU:",torch.cuda.get_device_name(0))
from liver_tumor.external import resolve_candidate,validate_candidate,package_versions,restore_output
from liver_tumor.utils import json_read,json_write,sha256_file
model_dir=resolve_candidate(INPUT_RUN)
settings=validate_candidate(model_dir,FROZEN)
output=Path(OUTPUT_ROOT)
output.mkdir(parents=True,exist_ok=True)
restored=restore_output(RESUME_OUTPUT,output,SOURCE_SHA256)
if restored and (output/"environment.json").exists():
    assert json_read(output/"environment.json")["packages"]==package_versions(),"Keep the same package versions when resuming the frozen external experiment"
json_write(output/"source_identity.json",{"external_source_sha256":SOURCE_SHA256,
    "frozen_calibration_source_sha256":FROZEN["source_sha256"],"model_settings":settings,
    "known_original_voxel_fingerprints":len(KNOWN_VOXEL_HASHES)})
json_write(output/"environment.json",{"packages":package_versions(),"gpu":torch.cuda.get_device_name(0)})
print("Verified selected V2 and paired locator:",model_dir)
print("Frozen settings:",settings)
print("Restored previous external output:",restored)
''')
    md("## 2. Run the real DICOM/SEG conversion smoke before clinical downloads\nThis includes generated CT slices, a highdicom binary segmentation, referenced-source frame alignment, HU conversion, and NIfTI geometry round-trip. Synthetic scores are software checks only. Failure here stops the job before any large clinical-data transfer.")
    code('''env=dict(os.environ)
env["PYTHONPATH"]=str(PACKAGE_ROOT)+os.pathsep+env.get("PYTHONPATH","")
subprocess.check_call([sys.executable,"-m","pytest","-q",str(PACKAGE_ROOT/"tests")],env=env)
''')
    md("## 3. Freeze the metadata-only external cohort\nOnly the original TCIA series are eligible (`analysis_result_id IS NULL`). No automatic/BAMF annotations, no choosing easier lesions, and no replacements. Source version, available patient metadata, selected UIDs, and sampling rule are saved before pixel data.")
    code('''from idc_index import IDCClient
from liver_tumor.external import get_cohort
client=IDCClient()
cohort=get_cohort(client,output,count=CASE_LIMIT)
print("IDC version:",cohort["idc_version"])
print("Available original patients:",cohort["available_patients"])
print("Locked selected IDs:",[p["patient_id"] for p in cohort["selected"]])
print("Minimum eligible after pre-inference QC:",cohort["minimum_eligible"])
''')
    md("## 4. Download selected series and verify/convert all references before inference\nImages are ordered by physical slice position, not names. The conversion verifies patient/study/frame/CT SOP references, binary segment labels, frame positions, orientation, pixel spacing, HU scaling and regular geometry. Whole liver is the union of the Liver and Tumor references; Liver_Remnant/vessels are not alternative liver masks. Labels never crop model inputs. Oblique/mismatched/incomplete/ambiguous data are logged as pre-inference QC exclusions, not silently resized. Exact voxel duplicates against MSD/LiTS and within the sample are excluded; there is no patient replacement. Too many QC failures stop before model scoring.")
    code('''from liver_tumor.external import prepare_external
deadline=JOB_STARTED+MAX_JOB_HOURS*3600-900
external_manifest=prepare_external(client,cohort,RAW_ROOT,CACHE_ROOT,output,KNOWN_VOXEL_HASHES,
    deadline=deadline,max_download_gib=MAX_DOWNLOAD_GIB)
print("Eligible fixed external patients:",len(external_manifest["cases"]))
print("Pre-inference exclusions:",external_manifest["excluded"])
print("Conversion overlays:",output/"conversion_diagnostics")
print("References preserved for local rescoring:",output/"references")
''')
    md("## 5. Score the two frozen models and retain every eligible patient's result\nA model/cohort/code lock is written before the first prediction. V1 uses its historical threshold 0.35; V2 uses the already-selected 0.50/0.90 settings. There is no threshold grid, optimization, replacement based on model performance, or reuse of the original exposed 21-patient test. Per-patient results support same-source/code retries, and no final summary is produced from a partial cohort.")
    code('''from liver_tumor.external import evaluate_external
remaining=MAX_JOB_HOURS-(time.monotonic()-JOB_STARTED)/3600-.25
allowed=min(MAX_INFERENCE_HOURS,remaining)
if allowed<.5:raise RuntimeError("Too little session time remains; preserve the complete output and resume this exact frozen job in a new session")
result=evaluate_external(model_dir,FROZEN,external_manifest,output,Path(CACHE_ROOT)/"model_control",
    device="cuda",batch_size=BATCH_SIZE,max_hours=allowed)
print(json.dumps(result,indent=2))
''')
    md("## 6. Save the full output, including reference masks\nDownload the complete `liver_external_crlm_v2` output. It contains both models' predictions, source/alignment provenance, reference masks, QC exclusions, per-case scores, summaries, paired Dice differences, model/cohort locks, and the first two predetermined example CTs. The models themselves are unchanged and already available in the selected input bundle.\n\nReport the external scores even if they are lower than validation. This sample does not establish HCC or healthy-patient specificity, and exact image hashes do not rule out all resampled duplicates. Dataset source/attribution: [TCIA collection DOI](https://doi.org/10.7937/QXK2-QG03), CC BY 4.0; [collection description](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/); original annotation provenance only.\n\nThe optional final cell also saves a universal nibabel wheel so the local viewer can install its previously missing imaging dependency without outbound network access.")
    code('''wheel_dir=output/"viewer_dependencies"
wheel_dir.mkdir(exist_ok=True)
try:
    subprocess.check_call([sys.executable,"-m","pip","download","--only-binary=:all:","--no-deps",
        "--dest",str(wheel_dir),"nibabel=="+package_versions()["nibabel"]])
    json_write(wheel_dir/"wheels.json",{p.name:sha256_file(p) for p in wheel_dir.glob("*.whl")})
except subprocess.CalledProcessError as error:
    print("Optional viewer wheel download failed; external scores remain saved:",error)
json_write(output/"dataset_attribution.json",{"collection":"Colorectal-Liver-Metastases",
    "doi":"10.7937/QXK2-QG03","license":"CC BY 4.0",
    "source":"https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/",
    "access":"NCI Imaging Data Commons; original CT and expert DICOM-SEG, excluding analysis-result annotations"})
print("Download complete output:",output)
print("Final comparison:",output/"external_results.json")
print("Progress:",json_read(output/"progress.json"))
''')
    for i,cell in enumerate(cells):cell["id"]=f"external-crlm-{i:02d}"
    notebook={"nbformat":4,"nbformat_minor":5,"metadata":{
        "kernelspec":{"display_name":"Python 3","name":"python3","language":"python"},
        "language_info":{"name":"python"}},"cells":cells}
    path=ROOT/"notebooks/kaggle_external_crlm_v2.ipynb"
    path.write_text(json.dumps(notebook,indent=1),encoding="utf-8")
    print("Built",path)
    return path


if __name__=="__main__":build()
