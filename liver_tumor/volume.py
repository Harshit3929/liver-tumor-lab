"""Canonical RAS volumes; the saved prediction always returns to the source grid."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

WINDOW = (-100.0, 400.0)
PREPROCESS_VERSION = 1


def _nib():
    try:
        import nibabel
        return nibabel
    except ImportError as exc:
        raise RuntimeError("NIfTI support requires nibabel. Install requirements-kaggle.txt.") from exc


@dataclass
class Volume:
    image: np.ndarray
    affine: np.ndarray
    original: object
    canonical: object

    @property
    def spacing(self):
        return np.linalg.norm(self.affine[:3, :3], axis=0)


def load_volume(path: str | Path) -> Volume:
    nib = _nib()
    original = nib.load(str(path))
    if len(original.shape) != 3 or min(original.shape) < 2:
        raise ValueError(f"Expected a 3D CT with at least two voxels per axis, got {original.shape}")
    if not np.isfinite(original.affine).all() or abs(np.linalg.det(original.affine[:3, :3])) < 1e-8:
        raise ValueError("Invalid or singular image affine")
    units = original.header.get_xyzt_units()[0]
    if units != "mm":
        raise ValueError(f"Expected NIfTI spatial units 'mm', got {units!r}; convert explicitly first")
    canonical = nib.as_closest_canonical(original)
    data = canonical.get_fdata(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("CT contains NaN or infinite intensities")
    spacing = np.linalg.norm(canonical.affine[:3, :3], axis=0)
    if np.any((spacing < 0.1) | (spacing > 15)):
        raise ValueError(f"Implausible spacing in mm: {spacing}")
    # Axis permutation/flip is supported; oblique data need a proper resampling pipeline.
    directions = canonical.affine[:3, :3] / spacing
    if not np.allclose(directions, np.eye(3), atol=0.015):
        raise ValueError("Oblique/sheared CT is not supported by this first release; resample to an orthogonal RAS grid")
    return Volume(data, canonical.affine, original, canonical)


def load_label(path: str | Path, volume: Volume) -> np.ndarray:
    nib = _nib()
    label = nib.as_closest_canonical(nib.load(str(path)))
    if label.shape != volume.image.shape or not np.allclose(label.affine, volume.affine, atol=1e-3):
        raise ValueError(f"Image/label geometry mismatch: {path}")
    array = label.get_fdata(dtype=np.float32)
    if not np.isfinite(array).all() or not np.isin(array, [0, 1, 2]).all():
        raise ValueError(f"Expected integer labels 0/1/2: {path}")
    return array.astype(np.uint8)


def body_crop(data: np.ndarray) -> tuple[int, int, int, int]:
    # Uses CT only. Never crop test inputs from reference annotations.
    body = np.any(data > -500, axis=2)
    rows = np.flatnonzero(body.any(axis=1))
    cols = np.flatnonzero(body.any(axis=0))
    if len(rows) == 0 or len(cols) == 0:
        return 0, data.shape[0], 0, data.shape[1]
    return (max(0, int(rows[0]) - 8), min(data.shape[0], int(rows[-1]) + 9),
            max(0, int(cols[0]) - 8), min(data.shape[1], int(cols[-1]) + 9))


def resize_plane(array: np.ndarray, shape: tuple[int, int], order: int = 1):
    result = zoom(array, (shape[0] / array.shape[0], shape[1] / array.shape[1]),
                  order=order, prefilter=False)
    if result.shape != shape:
        raise RuntimeError(f"Resize returned {result.shape}, expected {shape}")
    return result


def encode_volume(image: np.ndarray, size: int, label: np.ndarray | None = None):
    crop = body_crop(image)
    x0, x1, y0, y1 = crop
    depth = image.shape[2]
    x = np.empty((depth, size, size), dtype=np.float16)
    y = None if label is None else np.empty((depth, size, size), dtype=np.uint8)
    for z in range(depth):
        plane = image[x0:x1, y0:y1, z]
        plane = np.clip((plane - WINDOW[0]) / (WINDOW[1] - WINDOW[0]), 0, 1)
        x[z] = resize_plane(plane, (size, size))
        if y is not None:
            y[z] = resize_plane(label[x0:x1, y0:y1, z], (size, size), order=0)
    return x, y, list(crop)


def save_mask(mask_ras: np.ndarray, volume: Volume, path: str | Path) -> None:
    nib = _nib()
    if mask_ras.shape != volume.image.shape:
        raise ValueError("Prediction does not match canonical input shape")
    start = nib.orientations.io_orientation(volume.affine)
    end = nib.orientations.io_orientation(volume.original.affine)
    back = nib.orientations.ornt_transform(start, end)
    restored = nib.orientations.apply_orientation(mask_ras, back).astype(np.uint8)
    if restored.shape != volume.original.shape:
        raise ValueError("Inverse orientation failed")
    header = volume.original.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    result = nib.Nifti1Image(restored, volume.original.affine, header=header)
    result.set_qform(volume.original.get_qform(), int(volume.original.header["qform_code"]))
    result.set_sform(volume.original.get_sform(), int(volume.original.header["sform_code"]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(result, str(path))
