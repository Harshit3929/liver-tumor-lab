import zipfile

import pytest

from liver_tumor.run_input import extract_run_zip, resolve_run_input


def write_archive(path):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("export/liver_run/best.pt", b"checkpoint")
        z.writestr("export/liver_run/frozen_manifest.json", b'{"identity":"sample"}')
        z.writestr("export/liver_run/latest.pt", b"not needed for evaluation")
        z.writestr("liver_source/untrusted.py", b"must not be extracted")


def test_zip_input_is_discovered_and_extracts_only_required_files(tmp_path):
    inputs, scratch = tmp_path / "input", tmp_path / "scratch"
    (inputs / "uploaded-dataset").mkdir(parents=True)
    archive = inputs / "uploaded-dataset/results_kaggle_run_V1.zip"
    write_archive(archive)
    run = resolve_run_input(search_root=inputs, extraction_root=scratch)
    assert (run / "best.pt").read_bytes() == b"checkpoint"
    assert {p.name for p in run.iterdir()} == {"best.pt", "frozen_manifest.json"}
    assert archive.is_file()
    assert run.is_relative_to(scratch)
    assert resolve_run_input(archive, extraction_root=scratch) == run


def test_archive_traversal_is_rejected_before_writes(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../liver_run/best.pt", b"bad")
        z.writestr("../liver_run/frozen_manifest.json", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_run_zip(archive, tmp_path / "scratch")
    assert not (tmp_path / "liver_run").exists()


def test_multiple_runs_require_explicit_selection(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    for name in ("first.zip", "second.zip"):
        write_archive(inputs / name)
    with pytest.raises(ValueError, match="Matching ZIPs"):
        resolve_run_input(search_root=inputs, extraction_root=tmp_path / "scratch")


def test_unpacked_saved_output_still_supported(tmp_path):
    run = tmp_path / "input/liver_run"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"weights")
    (run / "frozen_manifest.json").write_text("{}")
    assert resolve_run_input(search_root=tmp_path / "input") == run


def test_completed_evaluation_zip_with_nested_model_is_accepted(tmp_path):
    archive = tmp_path / "1nd run results.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("liver_evaluation_v1/model/best.pt", b"verified V1 weights")
        z.writestr("liver_evaluation_v1/frozen_manifest.json", b"{}")
    root = resolve_run_input(archive, extraction_root=tmp_path / "scratch")
    assert (root / "best.pt").read_bytes() == b"verified V1 weights"
    assert (root / "frozen_manifest.json").is_file()


def test_v2_resume_zip_extracts_required_state_and_only_allowed_extras(tmp_path):
    from liver_tumor.roi import resolve_roi_resume
    archive = tmp_path / "roi.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("liver_roi_v2/latest.pt", b"latest")
        z.writestr("liver_roi_v2/frozen_roi_manifest.json", b"{}")
        z.writestr("liver_roi_v2/parent_manifest.json", b"parent")
        z.writestr("liver_roi_v2/stage1.pt", b"coarse")
        z.writestr("liver_roi_v2/coarse_validation/liver_0.npz", b"cached")
        z.writestr("liver_roi_v2/validation_best/diagnostics/liver_0.png", b"best image")
        z.writestr("liver_roi_v2/baseline_validation/summary.json", b"baseline")
        z.writestr("liver_roi_v2/unrelated.py", b"must not extract")
    root = resolve_roi_resume(archive, extraction_root=tmp_path / "resume")
    assert (root / "latest.pt").read_bytes() == b"latest"
    assert (root / "coarse_validation/liver_0.npz").is_file()
    assert (root / "validation_best/diagnostics/liver_0.png").read_bytes() == b"best image"
    assert (root / "baseline_validation/summary.json").read_bytes() == b"baseline"
    assert not (root / "unrelated.py").exists()
