"""Local website API. The evaluated inference implementation is unchanged."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import csv
import gzip
import io
import json
from pathlib import Path
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import nibabel as nib
import numpy as np
from PIL import Image
from pydantic import BaseModel
from scipy import ndimage

from .delivery import example_path, included_examples, load_example
from .metrics import CONNECTIVITY, volumetry
from .report import make_pdf, overlay_image
from .utils import json_read, json_write
from .volume import load_label, load_volume

ROOT = Path(__file__).resolve().parents[1]
AXES = {"axial": 2, "coronal": 1, "sagittal": 0}
MAX_UPLOAD = 512 * 1024 * 1024
CINE_MAX_AXIS = 256


@dataclass
class Case:
    name: str
    source: str
    path: Path
    volume: object
    prediction: np.ndarray | None = None
    reference: np.ndarray | None = None
    segmentation_path: Path | None = None
    report: dict = field(default_factory=dict)
    example_id: str | None = None
    identifier: str = field(default_factory=lambda: uuid.uuid4().hex)
    lesions: list = field(default_factory=list)
    focus: list = field(default_factory=list)

    def prepare(self):
        self.focus = (np.array(self.volume.image.shape) // 2).tolist()
        if self.prediction is None:
            return
        self.report = {**volumetry(self.prediction, self.volume.affine), **self.report}
        labels, _ = ndimage.label(self.prediction == 2, CONNECTIVITY)
        for index, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None:
                continue
            voxels = np.argwhere(labels[box] == index)
            center = np.rint(voxels.mean(axis=0) + [axis.start for axis in box]).astype(int).tolist()
            self.lesions.append({
                "id": index,
                "volume_ml": float(len(voxels) * abs(np.linalg.det(self.volume.affine[:3, :3])) / 1000),
                "max_bbox_mm": float(max((axis.stop - axis.start) * step
                                        for axis, step in zip(box, self.volume.spacing))),
                "center": center,
            })
        if self.lesions:
            self.focus = max(self.lesions, key=lambda item: item["volume_ml"])["center"]

    def data(self):
        return {
            "id": self.identifier, "name": self.name, "source": self.source,
            "example_id": self.example_id, "shape": list(self.volume.image.shape),
            "spacing": self.volume.spacing.tolist(), "focus": self.focus,
            "has_prediction": self.prediction is not None,
            "has_reference": self.reference is not None,
            "measurements": self.report if self.prediction is not None else None,
            "lesions": self.lesions,
            "prediction_origin": ("Saved Kaggle prediction" if self.source == "saved"
                                  else "Fresh local inference" if self.source == "inference"
                                  else "Uploaded segmentation" if self.prediction is not None else "CT only"),
        }


def slice_image(case, plane, index, source="prediction", level=80, width=300, opacity=.35):
    axis = AXES[plane]
    if not 0 <= index < case.volume.image.shape[axis]:
        raise HTTPException(422, "Slice index is outside this scan")
    mask = case.prediction if source == "prediction" else case.reference if source == "reference" else None
    if source == "reference" and case.reference is None:
        raise HTTPException(409, "This scan has no expert reference")
    # Selecting from a view avoids copying the full CT or mask for each slice.
    image = overlay_image(np.moveaxis(case.volume.image, axis, 0)[index],
                          None if mask is None else np.moveaxis(mask, axis, 0)[index],
                          level, width, opacity)
    remaining = [a for a in range(3) if a != axis]
    aspect = case.volume.spacing[remaining[1]] / case.volume.spacing[remaining[0]]
    return np.asarray(Image.fromarray(image).resize(
        (image.shape[1], max(1, round(image.shape[0] * aspect)))))


def cine_volume(case):
    """Pack sampled HU and both masks into little-endian 16-bit voxels."""
    shape = tuple(min(size, CINE_MAX_AXIS) for size in case.volume.image.shape)
    indices = np.ix_(*[
        (np.arange(count) * (size - 1) + (count - 1) // 2) // (count - 1)
        for size, count in zip(case.volume.image.shape, shape)
    ])
    # Values outside this range saturate in every supported CT window.
    hu = case.volume.image[indices]
    np.clip(hu, -400, 500, out=hu)
    np.rint(hu, out=hu)
    packed = (hu + 400).astype("<u2")
    for mask, shift in ((case.prediction, 10), (case.reference, 12)):
        if mask is not None:
            packed |= mask[indices].astype("<u2") << shift
    return shape, gzip.compress(packed.tobytes(order="C"), compresslevel=1)


class PredictionRequest(BaseModel):
    device: str = "auto"


def create_app(root=ROOT):
    root = Path(root)
    app = FastAPI(title="Liver Tumor Lab", docs_url="/api/docs", redoc_url=None)
    cases = OrderedDict()
    jobs = {}
    state_lock = threading.RLock()
    inference_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="liver-inference")
    app.state.cases, app.state.jobs = cases, jobs
    app.state.executor = executor
    examples = included_examples(root)

    def get_case(identifier):
        with state_lock:
            if identifier not in cases:
                raise HTTPException(404, "Scan session expired. Load the scan again.")
            cases.move_to_end(identifier)
            return cases[identifier]

    def store(case):
        case.prepare()
        with state_lock:
            cases[case.identifier] = case
            while len(cases) > 4:
                cases.popitem(last=False)
        return case.data()

    @app.middleware("http")
    async def local_boundaries(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return Response("Cross-origin requests are not accepted", status_code=403)
        result = await call_next(request)
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Referrer-Policy"] = "no-referrer"
        result.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
        return result

    @app.get("/api/health")
    def health():
        return {"status": "ok", "application": "Liver Tumor Lab website",
                "model_ready": all((root / "models" / name).is_file()
                                   for name in ("best.pt", "stage1.pt", "inference_config.json"))}

    @app.get("/api/project")
    def project():
        card_path = root / "models/model_card.json"
        card = json_read(card_path) if card_path.is_file() else None
        audit_path = root / "docs/results/CRLM_V2/external_review.json"
        audit = json_read(audit_path) if audit_path.is_file() else {}
        return {
            "model": card,
            "v1_control": audit.get("v1_control"),
            "examples": [{"id": item["id"], "selection": "Prespecified example; saved prediction"}
                         for item in examples],
            "guide": json_read(root / "website/content.json"),
            "documents": {
                key: (root / "output/pdf" / filename).is_file() for key, filename in
                {"guide": "PROJECT_GUIDE.pdf", "report": "PROJECT_REPORT.pdf"}.items()
            },
        }

    @app.post("/api/examples/{identifier}/load")
    def load_saved(identifier: str):
        example = next((item for item in examples if item["id"] == identifier), None)
        if example is None:
            raise HTTPException(404, "Unknown included example")
        with state_lock:
            existing = next((case for case in cases.values()
                             if case.example_id == identifier and case.source == "saved"), None)
        if existing:
            return existing.data()
        volume, pred, reference, report = load_example(root, example)
        return store(Case(identifier, "saved", example_path(root, example, "ct"), volume,
                          pred, reference, example_path(root, example, "prediction"), report, identifier))

    async def save_upload(upload, folder, stem):
        filename = (upload.filename or "").lower()
        if not filename.endswith((".nii", ".nii.gz")):
            raise HTTPException(422, "Upload a .nii or .nii.gz file")
        path = folder / (stem + (".nii.gz" if filename.endswith(".gz") else ".nii"))
        size = 0
        with path.open("wb") as target:
            while chunk := await upload.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, "Each uploaded file must be at most 512 MB")
                target.write(chunk)
        await upload.close()
        try:
            header = nib.load(path)
            if len(header.shape) != 3 or np.prod(header.shape, dtype=np.int64) > 250_000_000:
                raise ValueError("Expected a 3D image with at most 250 million voxels")
        except Exception as exc:
            raise HTTPException(422, f"Invalid NIfTI file: {exc}") from exc
        return path

    @app.post("/api/cases/upload")
    async def upload_case(ct: UploadFile = File(...), segmentation: UploadFile | None = File(None)):
        folder = root / "runs/web/uploads" / uuid.uuid4().hex
        folder.mkdir(parents=True, exist_ok=True)
        name = Path((ct.filename or "Uploaded CT").replace("\\", "/")).name
        path = await save_upload(ct, folder, "ct")
        seg_path = await save_upload(segmentation, folder, "segmentation") if segmentation else None
        # Image validation and decompression are run outside the event loop.
        from starlette.concurrency import run_in_threadpool
        def prepare():
            try:
                volume = load_volume(path)
                pred = load_label(seg_path, volume) if seg_path else None
                return store(Case(name, "upload", path, volume, pred, segmentation_path=seg_path))
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(422, str(exc)) from exc
        return await run_in_threadpool(prepare)

    @app.get("/api/cases/{identifier}")
    def case_data(identifier: str):
        return get_case(identifier).data()

    @app.get("/api/cases/{identifier}/cine-volume")
    def case_cine_volume(identifier: str):
        shape, content = cine_volume(get_case(identifier))
        return Response(content, media_type="application/octet-stream", headers={
            "Content-Encoding": "gzip",
            "X-Cine-Shape": ",".join(map(str, shape)),
        })

    @app.get("/api/cases/{identifier}/slice/{plane}/{index}")
    def image_slice(identifier: str, plane: str, index: int,
                    source: str = Query("prediction", pattern="^(prediction|reference|ct)$"),
                    level: int = Query(80, ge=-100, le=200), width: int = Query(300, ge=100, le=600),
                    opacity: float = Query(.35, ge=0, le=.8)):
        if plane not in AXES:
            raise HTTPException(422, "Plane must be axial, coronal or sagittal")
        image = slice_image(get_case(identifier), plane, index, source, level, width, opacity)
        output = io.BytesIO()
        Image.fromarray(image).save(output, format="PNG")
        return Response(output.getvalue(), media_type="image/png")

    def predict_job(job_id, case, device):
        import torch
        from .inference import predict_file
        job = jobs[job_id]
        try:
            job.update(status="running", stage="Running liver locator and ROI refinement",
                       started_at=time.time())
            if device == "cpu" or (device == "auto" and not torch.cuda.is_available()):
                torch.set_num_threads(min(4, torch.get_num_threads()))
            output = root / "runs/web/predictions" / job_id
            pred, volume, report = predict_file(
                root / "models/best.pt", case.path, output, device=device, batch_size=2)
            result = Case(case.name, "inference", case.path, volume, pred, case.reference,
                          output / "segmentation.nii.gz", report, case.example_id)
            data = store(result)
            job.update(status="completed", stage="Prediction ready", result=data,
                       completed_at=time.time())
        except Exception as exc:
            job.update(status="failed", stage="Inference stopped", error=str(exc),
                       completed_at=time.time())
        finally:
            inference_lock.release()

    @app.post("/api/cases/{identifier}/predict", status_code=202)
    def predict(identifier: str, options: PredictionRequest):
        case = get_case(identifier)
        if options.device not in ("auto", "cpu", "cuda"):
            raise HTTPException(422, "Compute must be auto, cpu or cuda")
        if not all((root / "models" / filename).is_file()
                   for filename in ("best.pt", "stage1.pt", "inference_config.json")):
            raise HTTPException(409, "The complete paired model is missing from models/")
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, "Another inference run is active. Wait for it to finish.")
        job_id = uuid.uuid4().hex
        jobs[job_id] = {"id": job_id, "status": "queued", "stage": "Preparing model",
                        "created_at": time.time(), "case_id": identifier}
        executor.submit(predict_job, job_id, case, options.device)
        return jobs[job_id].copy()

    @app.get("/api/jobs/{identifier}")
    def job_status(identifier: str):
        if identifier not in jobs:
            raise HTTPException(404, "Unknown inference job")
        return jobs[identifier].copy()

    @app.get("/api/cases/{identifier}/download/{kind}")
    def download(identifier: str, kind: str):
        case = get_case(identifier)
        if case.prediction is None:
            raise HTTPException(409, "Run inference or load a segmentation before exporting")
        report = {**case.report, "source": case.source, "case_name": case.name,
                  "prediction_origin": case.data()["prediction_origin"],
                  "component_details": case.lesions, "synthetic_only": False}
        if kind == "nifti":
            if not case.segmentation_path or not case.segmentation_path.is_file():
                raise HTTPException(404, "Segmentation file unavailable")
            return FileResponse(case.segmentation_path, filename="segmentation.nii.gz",
                                media_type="application/gzip")
        if kind == "json":
            return Response(json.dumps(report, indent=2), media_type="application/json",
                            headers={"Content-Disposition": 'attachment; filename="measurements.json"'})
        if kind == "csv":
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=["id", "volume_ml", "max_bbox_mm"])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames} for row in case.lesions)
            return Response(output.getvalue(), media_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="lesion_volumes.csv"'})
        if kind == "pdf":
            views = [(plane.capitalize(), slice_image(case, plane, case.focus[AXES[plane]]))
                     for plane in AXES]
            pdf = make_pdf(report, views, f"{case.data()['prediction_origin']} / {case.name}")
            return Response(pdf, media_type="application/pdf",
                            headers={"Content-Disposition": 'attachment; filename="scan_analysis.pdf"'})
        raise HTTPException(404, "Unknown export format")

    @app.get("/api/documents/{kind}")
    def document(kind: str):
        names = {"guide": "PROJECT_GUIDE.pdf", "report": "PROJECT_REPORT.pdf",
                 "sample": "sample_analysis.pdf"}
        if kind not in names:
            raise HTTPException(404, "Unknown document")
        path = root / "output/pdf" / names[kind]
        if not path.is_file():
            raise HTTPException(404, "This document has not been generated yet")
        return FileResponse(path, filename=path.name, media_type="application/pdf")

    @app.get("/api/evaluation-chart")
    def chart():
        return FileResponse(root / "docs/results/CRLM_V2/external_results.png", media_type="image/png")

    app.mount("/", StaticFiles(directory=root / "website", html=True), name="website")
    return app


app = create_app()
