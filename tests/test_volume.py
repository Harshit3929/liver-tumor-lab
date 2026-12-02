import numpy as np
import pytest

from liver_tumor.volume import encode_volume, load_label, load_volume, save_mask


def test_encode_crop_does_not_depend_on_reference_mask():
    image = np.full((32, 40, 6), -1000, np.float32)
    image[10:22, 12:28] = 75
    label = np.zeros_like(image, dtype=np.uint8)
    label[12:20, 16:24] = 2
    a, _, crop_a = encode_volume(image, 32)
    b, y, crop_b = encode_volume(image, 32, label)
    np.testing.assert_array_equal(a, b)
    assert crop_a == crop_b
    assert y.dtype == np.uint8
    assert set(np.unique(y)) <= {0, 2}


def test_nifti_orientation_export_roundtrip(tmp_path):
    nib = pytest.importorskip("nibabel")
    # Nontrivial axis permutation and flip, preserving an orthogonal grid.
    affine = np.array([[0, -2, 0, 50], [3, 0, 0, -20], [0, 0, -4, 100], [0, 0, 0, 1]], float)
    data = np.arange(8 * 10 * 6, dtype=np.float32).reshape(8, 10, 6)
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, tmp_path / "scan.nii.gz")
    volume = load_volume(tmp_path / "scan.nii.gz")
    canonical_mask = (volume.image % 3).astype(np.uint8)
    save_mask(canonical_mask, volume, tmp_path / "mask.nii.gz")
    exported = nib.load(tmp_path / "mask.nii.gz")
    assert exported.shape == image.shape
    np.testing.assert_allclose(exported.affine, affine)
    np.testing.assert_array_equal(exported.get_fdata(), data % 3)


def test_geometry_mismatch_is_not_silently_resized(tmp_path):
    nib = pytest.importorskip("nibabel")
    image = nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), np.eye(4))
    image.header.set_xyzt_units("mm")
    nib.save(image, tmp_path / "scan.nii.gz")
    mask = nib.Nifti1Image(np.zeros((8, 8, 7), np.uint8), np.eye(4))
    mask.header.set_xyzt_units("mm")
    nib.save(mask, tmp_path / "mask.nii.gz")
    volume = load_volume(tmp_path / "scan.nii.gz")
    with pytest.raises(ValueError, match="geometry mismatch"):
        load_label(tmp_path / "mask.nii.gz", volume)
