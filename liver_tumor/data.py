from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np

from .utils import json_read, json_write, object_hash, sha256_file
from .volume import PREPROCESS_VERSION, encode_volume, load_label, load_volume


def discover(root: str | Path):
    root = Path(root).resolve()
    # Explicit dataset root only: don't silently mix copies or inspect unrelated folders.
    if not (root / "imagesTr").is_dir() or not (root / "labelsTr").is_dir():
        raise ValueError("Set --source to the Task03_Liver directory containing imagesTr/ and labelsTr/")
    images = sorted(p for p in (root / "imagesTr").iterdir() if p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith("._"))
    cases = []
    for image in images:
        label = root / "labelsTr" / image.name
        if not label.is_file():
            raise ValueError(f"Missing annotation for {image.name}; cannot assume a negative case")
        case_id = image.name.removesuffix(".gz").removesuffix(".nii")
        cases.append({"id": case_id, "image": str(image), "label": str(label)})
    if not cases:
        raise ValueError("No labeled NIfTI cases found")
    label_names = {p.name for p in (root / "labelsTr").iterdir() if p.name.endswith((".nii", ".nii.gz")) and not p.name.startswith("._")}
    if label_names != {Path(c["image"]).name for c in cases}:
        raise ValueError("Unpaired annotation files found; inspect the dataset root")
    return cases


def _stratified_ids(cases, seed=42):
    if len(cases) < 10:
        raise ValueError("Need at least 10 patients for train/validation/test. Use synthetic smoke instead.")
    # Round-robin within strata approximates their proportions even for small strata.
    # Hash-based ordering is stable across directory listings and Python versions.
    groups = {}
    for c in cases:
        key = "negative" if c["tumor_voxels"] == 0 else "small_burden" if c["tumor_voxels"] < 10000 else "large_burden"
        groups.setdefault(key, []).append(c["id"])
    for ids in groups.values():
        ids.sort(key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest())
    # Proportional stratified allocation with exact overall target sizes.
    n = len(cases)
    ntest = max(1, round(n * 21 / 131))
    nval = max(1, round(n * 20 / 131))
    targets = {"train": n - ntest - nval, "validation": nval, "test": ntest}
    result = {key: [] for key in targets}
    for key in sorted(groups):
        ids = groups[key]
        for i, cid in enumerate(ids):
            available = [s for s in targets if len(result[s]) < targets[s]]
            # Favor each split's remaining capacity, accounting for this stratum's assignments.
            taken = {s: sum(x in result[s] for x in ids[:i]) for s in targets}
            selected = max(available, key=lambda s: ((i + 1) * targets[s] / n - taken[s], targets[s] - len(result[s])))
            result[selected].append(cid)
    return {k: sorted(v) for k, v in result.items()}


def validate_manifest(manifest):
    cases = manifest["cases"]
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case identifiers")
    groups = [set(manifest["splits"][s]) for s in ("train", "validation", "test")]
    if any(groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Patient leakage between partitions")
    if set.union(*groups) != set(ids) or any(not g for g in groups):
        raise ValueError("Splits must partition all patients with no empty partition")
    fingerprints = [c["voxel_sha256"] for c in cases]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Duplicate image content across patient identifiers")
    expected = object_hash({k: v for k, v in manifest.items() if k != "identity"})
    if manifest.get("identity") != expected:
        raise ValueError("Manifest was modified; its identity no longer matches")


def prepare(source, output, size=320, seed=42):
    output = Path(output).resolve()
    final = output / "manifest.json"
    inputs = discover(source)
    if size < 32 or size % 16:
        raise ValueError("Image size must be a multiple of 16 and at least 32")
    if final.exists():
        old = json_read(final)
        validate_manifest(old)
        expected = [(c["id"], c["image"], c["label"]) for c in inputs]
        if old["size"] != size or old["seed"] != seed or old["preprocess_version"] != PREPROCESS_VERSION:
            raise ValueError("Existing manifest uses different preprocessing/splits. Use a new cache directory.")
        if expected != [(c["id"], c["image"], c["label"]) for c in old["cases"]]:
            raise ValueError("Dataset input list changed. Use a new cache directory.")
        for c in old["cases"]:
            if sha256_file(c["image"]) != c["image_sha256"] or sha256_file(c["label"]) != c["label_sha256"]:
                raise ValueError(f"Source file changed: {c['id']}")
            for item in ("x", "y"):
                if sha256_file(output / c[item]) != c[item + "_sha256"]:
                    raise ValueError(f"Cache integrity failed: {c['id']} {item}")
        print(f"Reusing verified frozen manifest: {final}", flush=True)
        return final
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    from tqdm import tqdm
    for entry in tqdm(inputs, desc="Prepare CT volumes"):
        cid = entry["id"]
        meta_path = output / cid / "case.json"
        image_hash, label_hash = sha256_file(entry["image"]), sha256_file(entry["label"])
        # A completed per-case cache can be reused after an interrupted preparation.
        if meta_path.exists():
            old = json_read(meta_path)
            if (old.get("image_sha256"), old.get("label_sha256"), old.get("size"), old.get("preprocess_version")) == (image_hash, label_hash, size, PREPROCESS_VERSION):
                if all((output / old[k]).is_file() and sha256_file(output / old[k]) == old[k + "_sha256"] for k in ("x", "y")):
                    cases.append(old)
                    continue
        volume = load_volume(entry["image"])
        label = load_label(entry["label"], volume)
        # Canonical floating-point voxels catch duplicate scans repackaged with different gzip headers.
        voxel_hash = hashlib.sha256(np.ascontiguousarray(volume.image).tobytes()).hexdigest()
        estimated = volume.image.shape[2] * size * size * 3 + 512 * 1024**2
        import shutil
        if shutil.disk_usage(output).free < estimated:
            raise OSError("Insufficient cache space; attach a prepared dataset or choose larger scratch storage")
        x, y, crop = encode_volume(volume.image, size, label)
        case_dir = output / cid
        case_dir.mkdir(exist_ok=True)
        for name, array in (("x", x), ("y", y)):
            with (case_dir / (name + ".npy.tmp")).open("wb") as f:
                np.save(f, array)
            os.replace(case_dir / (name + ".npy.tmp"), case_dir / (name + ".npy"))
        case = {**entry, "patient_group": cid, "source": "MSD_Task03_LiTS", "size": size,
                "preprocess_version": PREPROCESS_VERSION, "image_sha256": image_hash, "label_sha256": label_hash,
                "voxel_sha256": voxel_hash, "shape": list(volume.image.shape), "affine": volume.affine.tolist(),
                "spacing": volume.spacing.tolist(), "crop": crop, "tumor_voxels": int(np.count_nonzero(label == 2)),
                "tumor_slices": np.flatnonzero(np.any(y == 2, axis=(1, 2))).tolist(),
                "liver_slices": np.flatnonzero(np.any(y > 0, axis=(1, 2))).tolist(),
                "x": f"{cid}/x.npy", "y": f"{cid}/y.npy"}
        case.update({k + "_sha256": sha256_file(output / case[k]) for k in ("x", "y")})
        json_write(meta_path, case)
        cases.append(case)
    manifest = {"version": 1, "preprocess_version": PREPROCESS_VERSION, "size": size, "seed": seed,
                "cases": cases, "splits": _stratified_ids(cases, seed),
                "normalization": {"hu_min": -100, "hu_max": 400, "range": [0, 1]},
                "protocol": "single patient-level holdout; no cross-validation; whole liver includes tumor"}
    manifest["identity"] = object_hash(manifest)
    validate_manifest(manifest)
    json_write(final, manifest)
    print({s: len(ids) for s, ids in manifest["splits"].items()}, flush=True)
    return final


def open_manifest(path):
    manifest = json_read(path)
    validate_manifest(manifest)
    return manifest, Path(path).resolve().parent


def source_paths(case, source_root=None):
    """Resolve file locations without modifying the original patient/split identity."""
    if source_root is None:
        return Path(case["image"]), Path(case["label"])
    source_root = Path(source_root)
    return (source_root / "imagesTr" / Path(case["image"]).name,
            source_root / "labelsTr" / Path(case["label"]).name)


def prepare_evaluation_cache(manifest_path, source_root, output, splits=("validation", "test")):
    """Recreate only held-out caches, checking every file against the frozen run.

    The original manifest and patient split stay immutable. Runtime paths can
    change when a Kaggle input is mounted in a new session.
    """
    manifest, _ = open_manifest(manifest_path)
    if not splits or any(s not in ("validation", "test") for s in splits):
        raise ValueError("Evaluation preparation supports validation/test partitions only")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = set().union(*(set(manifest["splits"][s]) for s in splits))
    from tqdm import tqdm
    for case in tqdm([c for c in manifest["cases"] if c["id"] in selected], desc="Verify frozen evaluation cases"):
        image_path, label_path = source_paths(case, source_root)
        for path, key in ((image_path, "image"), (label_path, "label")):
            if not path.is_file() or sha256_file(path) != case[key + "_sha256"]:
                raise ValueError(f"Source bytes do not match the original run: {case['id']} {key}")
        if all((output / case[k]).is_file() and sha256_file(output / case[k]) == case[k + "_sha256"] for k in ("x", "y")):
            continue
        volume = load_volume(image_path)
        label = load_label(label_path, volume)
        if list(volume.image.shape) != case["shape"] or not np.allclose(volume.affine, case["affine"], atol=1e-3):
            raise ValueError(f"Source geometry does not match the original run: {case['id']}")
        x, y, crop = encode_volume(volume.image, manifest["size"], label)
        if crop != case["crop"]:
            raise ValueError(f"Preprocessing crop changed: {case['id']}")
        for key, array in (("x", x), ("y", y)):
            path = output / case[key]
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".tmp")
            with temp.open("wb") as f:
                np.save(f, array)
            if sha256_file(temp) != case[key + "_sha256"]:
                raise ValueError(f"Recreated cache is not identical to the original run: {case['id']} {key}")
            os.replace(temp, path)
    frozen = output / "manifest.json"
    json_write(frozen, manifest)
    json_write(output / "runtime_paths.json", {"source_root": str(Path(source_root).resolve()),
        "manifest_identity": manifest["identity"], "prepared_splits": list(splits), "n_cases": len(selected)})
    return frozen


class SliceDataset:
    """Deterministic sampling from training patients only, with mmap-backed volume caches."""
    def __init__(self, manifest, root, length, seed=42, context_mm=2.5, augment=True):
        self.cases = [c for c in manifest["cases"] if c["id"] in manifest["splits"]["train"]]
        self.root, self.length, self.seed = Path(root), length, seed
        self.context_mm, self.augment, self.epoch = context_mm, augment, 0
        self._cache = {}

    def __len__(self):
        return self.length

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * self.length + index)
        case = self.cases[int(rng.integers(len(self.cases)))]
        if case["id"] not in self._cache:
            if len(self._cache) >= 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[case["id"]] = (np.load(self.root / case["x"], mmap_mode="r"), np.load(self.root / case["y"], mmap_mode="r"))
        x, y = self._cache[case["id"]]
        choice = rng.random()
        pool = case["tumor_slices"] if choice < 0.6 else case["liver_slices"] if choice < 0.9 else []
        z = int(rng.choice(pool)) if pool else int(rng.integers(len(x)))
        step = max(1, int(round(self.context_mm / case["spacing"][2])))
        indices = np.clip(z + np.arange(-2, 3) * step, 0, len(x) - 1)
        inputs, target = np.asarray(x[indices], dtype=np.float32), np.array(y[z], dtype=np.int64)
        if self.augment:
            size = target.shape[0]
            # Zoom around lesions on half the positive examples; ordinary full-FOV examples remain.
            if choice < 0.6 and np.any(target == 2) and rng.random() < 0.5:
                points = np.argwhere(target == 2)
                cy, cx = points[int(rng.integers(len(points)))]
                side = int(rng.integers(max(16, size // 2), size + 1))
                y0, x0 = np.clip([cy - side // 2, cx - side // 2], 0, size - side)
                from scipy.ndimage import zoom
                inputs = zoom(inputs[:, y0:y0 + side, x0:x0 + side], (1, size / side, size / side), order=1, prefilter=False)
                target = zoom(target[y0:y0 + side, x0:x0 + side], (size / side, size / side), order=0, prefilter=False)
            for axis in (1, 2):
                if rng.random() < 0.5:
                    inputs, target = np.flip(inputs, axis), np.flip(target, axis - 1)
            k = int(rng.integers(4))
            inputs, target = np.rot90(inputs, k, axes=(1, 2)), np.rot90(target, k)
            inputs = np.power(np.clip(inputs, 0, 1), rng.uniform(0.85, 1.15))
            inputs += rng.normal(0, 0.01, inputs.shape).astype(np.float32)
        import torch
        return torch.from_numpy(np.ascontiguousarray(inputs.clip(0, 1))), torch.from_numpy(np.ascontiguousarray(target))
