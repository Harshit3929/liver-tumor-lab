"""Locate a saved run, including an unextracted Kaggle dataset ZIP."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

from .utils import sha256_file


def extract_run_zip(archive, destination, manifest_name="frozen_manifest.json", checkpoint_name="best.pt",
                    optional_files=(), optional_prefixes=()):
    """Extract the required run files and explicitly allowed resume data only."""
    archive, destination = Path(archive), Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        members = {}
        for info in z.infolist():
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if (path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts)
                    or any(part in {"Future-Ideas", ".claude", ".codex", ".git"} for part in path.parts)):
                raise ValueError(f"Unsafe archive path: {info.filename}")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Archive symlink is not supported: {info.filename}")
            if info.is_dir():
                continue
            if path in members:
                raise ValueError(f"Duplicate archive member: {info.filename}")
            members[path] = info
        matches = []
        for path in members:
            if path.name != manifest_name:
                continue
            direct, nested = path.parent / checkpoint_name, path.parent / "model" / checkpoint_name
            if direct in members or nested in members:
                matches.append((path.parent, direct if direct in members else nested))
        if len(matches) != 1:
            raise ValueError(f"ZIP must contain exactly one run with {checkpoint_name} and {manifest_name}; found {len(matches)}")
        parent, checkpoint_member = matches[0]
        selected = {checkpoint_name: members[checkpoint_member], manifest_name: members[parent / manifest_name]}
        for path, info in members.items():
            if not path.is_relative_to(parent):
                continue
            relative = path.relative_to(parent).as_posix()
            if relative in optional_files or any(relative.startswith(prefix.rstrip("/") + "/") for prefix in optional_prefixes):
                selected[relative] = info
        total = sum(info.file_size for info in selected.values())
        if total > 4 * 1024**3:
            raise ValueError("Saved-run files exceed the supported 4 GiB extraction size")
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / sha256_file(archive)[:20] / ("liver_run" if manifest_name == "frozen_manifest.json" else "roi_run")
        if shutil.disk_usage(destination).free < total + 512 * 1024**2:
            raise OSError("Insufficient space for the saved-run input")
        target.mkdir(parents=True, exist_ok=True)
        for relative, info in selected.items():
            path = target.joinpath(*PurePosixPath(relative).parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".part")
            # Read the ZIP stream to EOF so zipfile checks its CRC. Fixed output
            # names and a dedicated target prevent paths from escaping extraction.
            with z.open(info) as source, temp.open("wb") as output:
                shutil.copyfileobj(source, output, 8 * 1024**2)
            os.replace(temp, path)
    return target


def _normalize_run_directory(path, extraction_root):
    if (path / "best.pt").is_file():
        return path
    # Completed evaluation outputs store the same V1 weights under model/.
    model = path / "model" / "best.pt"
    target = Path(extraction_root) / (sha256_file(model)[:16] + sha256_file(path / "frozen_manifest.json")[:12]) / "liver_run"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, target / "best.pt")
    shutil.copy2(path / "frozen_manifest.json", target / "frozen_manifest.json")
    return target


def resolve_run_input(input_run="", search_root="/kaggle/input", extraction_root="/kaggle/temp/liver_run_input"):
    if input_run:
        path = Path(input_run)
        if path.is_file() and path.suffix.lower() == ".zip":
            return extract_run_zip(path, extraction_root)
        if ((path / "best.pt").is_file() or (path / "model/best.pt").is_file()) and (path / "frozen_manifest.json").is_file():
            return _normalize_run_directory(path, extraction_root)
        raise ValueError("INPUT_RUN must be a run directory or the full path to its ZIP file")
    search_root = Path(search_root)
    unpacked = [p.parent for p in search_root.rglob("frozen_manifest.json") if
                (p.parent / "best.pt").is_file() or (p.parent / "model/best.pt").is_file()]
    if len(unpacked) == 1:
        return _normalize_run_directory(unpacked[0], extraction_root)
    if len(unpacked) > 1:
        raise ValueError(f"Multiple saved runs found; set INPUT_RUN explicitly: {unpacked}")
    archives = []
    for archive in search_root.rglob("*"):
        if not archive.is_file() or archive.suffix.lower() != ".zip":
            continue
        try:
            with zipfile.ZipFile(archive) as z:
                names = {PurePosixPath(name.replace("\\", "/")) for name in z.namelist()}
                if any(p.name == "frozen_manifest.json" and
                       (p.parent / "best.pt" in names or p.parent / "model/best.pt" in names) for p in names):
                    archives.append(archive)
        except zipfile.BadZipFile:
            continue
    if len(archives) != 1:
        raise ValueError(f"Attach the V1 run output or results_kaggle_run_V1.zip, or set INPUT_RUN explicitly. Matching ZIPs: {archives}")
    return extract_run_zip(archives[0], extraction_root)
