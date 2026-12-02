from pathlib import Path
import time

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pytest

from liver_tumor.web import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client():
    app = create_app(ROOT)
    with TestClient(app) as browser:
        yield browser
    app.state.executor.shutdown(wait=True)


def nifti_bytes(tmp_path, values=None, units="mm"):
    path = tmp_path / "tiny.nii.gz"
    values = np.full((16, 18, 12), 50, dtype=np.int16) if values is None else values
    image = nib.Nifti1Image(values, np.diag([1., 1., 2., 1.]))
    image.header.set_xyzt_units(units)
    nib.save(image, path)
    return path.read_bytes()


def test_local_site_boots_and_has_six_real_tabs(client):
    assert client.get("/api/health").json()["status"] == "ok"
    html = client.get("/")
    assert html.status_code == 200
    assert html.text.count('role="tabpanel"') == 6
    assert "streamlit" not in html.text.lower()
    data = client.get("/api/project").json()
    assert len(data["guide"]["tabs"]) == 6
    assert len(data["guide"]["metrics"]) >= 12
    assert client.get("/app.js").status_code == 200
    assert client.get("/styles.css").status_code == 200
    assert client.get("/api/cases/not-a-case").status_code == 404
    assert client.post("/api/examples/not-an-example/load").status_code == 404


def test_frontend_ids_links_and_guide_tabs_are_consistent():
    from collections import Counter
    from html.parser import HTMLParser
    import json
    import re
    class Markup(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = []
            self.tabs = []
        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if "id" in values:
                self.ids.append(values["id"])
            if values.get("role") == "tab":
                self.tabs.append(values)
    markup = Markup()
    markup.feed((ROOT / "website/index.html").read_text(encoding="utf-8"))
    assert not [name for name, count in Counter(markup.ids).items() if count > 1]
    ids = set(markup.ids)
    for tab in markup.tabs:
        assert tab["aria-controls"] in ids
    # Literal JS element references must resolve; plane IDs are generated dynamically.
    script = (ROOT / "website/app.js").read_text(encoding="utf-8")
    ids.update(re.findall(r'id="([a-z-]+)"', script))  # Markup inserted by JS, e.g. job results.
    for element in re.findall(r'\$\("([a-z-]+)"\)', script):
        assert element in ids, element
    guide = json.loads((ROOT / "website/content.json").read_text(encoding="utf-8"))
    assert {tab["id"] for tab in guide["tabs"]} == {tab["id"].removeprefix("tab-") for tab in markup.tabs}


def test_ct_upload_reference_boundary_and_original_grid_exports(client, tmp_path):
    label = np.ones((16, 18, 12), dtype=np.uint8)
    label[3:7, 4:8, 5:8] = 2
    ct = nifti_bytes(tmp_path)
    mask = nifti_bytes(tmp_path, label)
    response = client.post("/api/cases/upload", files={
        "ct": ("scan.nii.gz", ct), "segmentation": ("mask.nii.gz", mask)})
    assert response.status_code == 200, response.text
    case = response.json()
    assert case["source"] == "upload" and case["has_prediction"]
    assert case["has_reference"] is False  # Imported labels are not declared expert GT.
    assert case["measurements"]["lesion_count"] == 1
    assert case["measurements"]["tumor_ml"] == pytest.approx(48 * 2 / 1000)
    url = "/api/cases/" + case["id"]
    assert client.get(url + "/slice/axial/5").headers["content-type"] == "image/png"
    assert client.get(url + "/slice/coronal/5?source=ct").status_code == 200
    assert client.get(url + "/slice/axial/500").status_code == 422
    assert client.get(url + "/slice/axial/5?source=reference").status_code == 409
    assert client.get(url + "/slice/axial/5?opacity=8").status_code == 422
    assert client.get(url + "/download/json").json()["prediction_origin"] == "Uploaded segmentation"
    assert "max_bbox_mm" in client.get(url + "/download/csv").text
    assert client.get(url + "/download/pdf").content.startswith(b"%PDF")
    exported = tmp_path / "export.nii.gz"
    exported.write_bytes(client.get(url + "/download/nifti").content)
    assert np.array_equal(nib.load(exported).get_fdata(), label)
    assert client.get("/api/documents/unknown").status_code == 404


def test_rejects_invalid_files_units_and_foreign_origins(client, tmp_path):
    assert client.post("/api/cases/upload", files={"ct": ("x.nii.gz", b"not nifti")}).status_code == 422
    assert client.post("/api/cases/upload", files={"ct": ("x.txt", b"text")}).status_code == 422
    bad_units = nifti_bytes(tmp_path, units="unknown")
    response = client.post("/api/cases/upload", files={"ct": ("x.nii.gz", bad_units)})
    assert response.status_code == 422 and "units" in response.json()["detail"]
    assert client.post("/api/examples/example/load", headers={"Origin": "https://foreign.test"}).status_code == 403


def test_cine_volume_preserves_sampled_ct_and_overlay_coordinates(client, tmp_path):
    shape = (265, 4, 3)
    ct = np.arange(np.prod(shape), dtype=np.int16).reshape(shape) % 1000 - 500
    mask = (np.arange(np.prod(shape)).reshape(shape) % 3).astype(np.uint8)
    ct_file = nifti_bytes(tmp_path, ct)
    mask_file = nifti_bytes(tmp_path, mask)
    case = client.post("/api/cases/upload", files={
        "ct": ("ct.nii.gz", ct_file), "segmentation": ("mask.nii.gz", mask_file),
    }).json()
    response = client.get(f"/api/cases/{case['id']}/cine-volume")
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-cine-shape"] == "256,4,3"
    packed = np.frombuffer(response.content, dtype="<u2").reshape(256, 4, 3)
    positions = np.floor(np.linspace(0, shape[0] - 1, packed.shape[0]) + .5).astype(int)
    np.testing.assert_array_equal((packed & 1023).astype(int) - 400, np.clip(ct[positions], -400, 500))
    np.testing.assert_array_equal((packed >> 10) & 3, mask[positions])
    assert np.all(packed >> 12 == 0)


def test_prediction_job_returns_fresh_result_and_keeps_errors_visible(client, tmp_path, monkeypatch):
    import liver_tumor.inference
    import liver_tumor.volume
    case = client.post("/api/cases/upload", files={"ct": ("x.nii.gz", nifti_bytes(tmp_path))}).json()
    url = "/api/cases/" + case["id"]
    assert client.get(url + "/download/json").status_code == 409
    def fake_predict(checkpoint, image, output, **kwargs):
        volume = liver_tumor.volume.load_volume(image)
        pred = np.ones_like(volume.image, dtype=np.uint8)
        pred[3:7, 4:8, 5:8] = 2
        Path(output).mkdir(parents=True, exist_ok=True)
        liver_tumor.volume.save_mask(pred, volume, Path(output) / "segmentation.nii.gz")
        return pred, volume, {"model_sha256": "test model", "tumor_threshold": .5}
    monkeypatch.setattr(liver_tumor.inference, "predict_file", fake_predict)
    response = client.post(url + "/predict", json={"device": "cpu"})
    assert response.status_code == 202
    job_id = response.json()["id"]
    for _ in range(100):
        job = client.get("/api/jobs/" + job_id).json()
        if job["status"] in {"completed", "failed"}:
            break
        time.sleep(.02)
    assert job["status"] == "completed", job
    assert job["result"]["source"] == "inference"
    assert job["result"]["measurements"]["lesion_count"] == 1
    assert client.post(url + "/predict", json={"device": "tpu"}).status_code == 422
    def broken(*args, **kwargs):
        raise RuntimeError("Visible model failure")
    monkeypatch.setattr(liver_tumor.inference, "predict_file", broken)
    job_id = client.post(url + "/predict", json={"device": "cpu"}).json()["id"]
    for _ in range(100):
        job = client.get("/api/jobs/" + job_id).json()
        if job["status"] == "failed":
            break
        time.sleep(.02)
    assert job["status"] == "failed" and "Visible model failure" in job["error"]
