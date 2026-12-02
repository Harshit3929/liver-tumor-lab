"""Strict CT/DICOM-SEG conversion for the external CRLM evaluation.

No reference-mask-based input crop, filename-based slice ordering, or resampling.
Optional DICOM/NIfTI libraries are imported only when conversion is requested.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from .utils import json_write, sha256_file


class GeometryError(ValueError):
    """Pre-inference annotation/geometry QC failure; never a model-based exclusion."""


def check(condition, message):
    if not condition:
        raise GeometryError(message)


def ct_geometry(headers):
    check(len(headers) >= 2, "CT requires at least two single-frame slices")
    first = headers[0]
    orientation = np.asarray(first.ImageOrientationPatient, dtype=float)
    spacing = np.asarray(first.PixelSpacing, dtype=float)
    check(orientation.shape == (6,) and spacing.shape == (2,), "Missing CT plane geometry")
    col, row = orientation[:3], orientation[3:]
    check(np.isfinite(orientation).all() and np.allclose([np.linalg.norm(col), np.linalg.norm(row), np.dot(col, row)], [1, 1, 0], atol=1e-4), "Non-orthonormal CT orientation")
    check(np.isfinite(spacing).all() and np.all((spacing >= .1) & (spacing <= 15)), "Invalid CT pixel spacing")
    normal = np.cross(col, row)
    positions, uids = [], []
    series, study, frame, patient = str(first.SeriesInstanceUID), str(first.StudyInstanceUID), str(first.FrameOfReferenceUID), str(first.PatientID)
    for ds in headers:
        check(str(ds.Modality) == "CT" and int(getattr(ds, "NumberOfFrames", 1)) == 1, "Only single-frame CT is supported")
        check((str(ds.SeriesInstanceUID), str(ds.StudyInstanceUID), str(ds.FrameOfReferenceUID), str(ds.PatientID)) == (series, study, frame, patient), "Mixed CT series/study/frame/patient")
        check((int(ds.Rows), int(ds.Columns)) == (int(first.Rows), int(first.Columns)), "Varying CT dimensions")
        check(np.allclose(ds.ImageOrientationPatient, orientation, atol=1e-4) and np.allclose(ds.PixelSpacing, spacing, atol=1e-5), "Varying CT orientation/spacing")
        position = np.asarray(ds.ImagePositionPatient, float)
        check(position.shape == (3,) and np.isfinite(position).all(), "Invalid CT image position")
        positions.append(position)
        uids.append(str(ds.SOPInstanceUID))
    check(len(set(uids)) == len(uids), "Duplicate CT SOP instance")
    positions = np.asarray(positions)
    order = np.argsort(positions @ normal)
    sorted_positions = positions[order]
    differences = np.diff(sorted_positions @ normal)
    gap = float(np.median(differences))
    check(.1 <= gap <= 15 and np.allclose(differences, gap, atol=max(.001, gap * .01), rtol=0), "Duplicate, missing, or irregular CT slices")
    check(np.allclose(sorted_positions, sorted_positions[0] + np.arange(len(headers))[:, None] * normal * gap, atol=.02), "Gantry tilt or inconsistent CT slice origins")
    lps = np.eye(4)
    # pixel_array.T uses (column, row, slice): DICOM PixelSpacing is (row, column).
    lps[:3, 0], lps[:3, 1], lps[:3, 2] = col * spacing[1], row * spacing[0], normal * gap
    lps[:3, 3] = sorted_positions[0]
    ras = np.diag([-1, -1, 1, 1]) @ lps
    directions = np.abs(ras[:3, :3] / np.linalg.norm(ras[:3, :3], axis=0))
    check(len(set(directions.argmax(axis=0).tolist())) == 3 and np.allclose(directions.max(axis=0), 1, atol=1e-4)
          and np.allclose(np.sort(directions, axis=0)[:2], 0, atol=.015), "Oblique CT requires a separately validated resampling pipeline")
    return order.tolist(), ras


def segment_mapping(descriptions):
    labels = {int(d.SegmentNumber): str(d.SegmentLabel).strip() for d in descriptions}
    check(len(labels) == len(descriptions), "Duplicate SEG segment number")
    liver = [n for n, name in labels.items() if name.casefold() == "liver"]
    tumors = [n for n, name in labels.items() if re.fullmatch(r"tumou?r(?:[_\s-]?\d+)?", name, re.IGNORECASE)]
    check(len(liver) == 1 and tumors, "Need exactly one Liver and at least one Tumor[_n] reference segment; missing masks are not negative cases")
    # Provenance participates in the frozen manifest hash. String keys preserve
    # JSON round-trip ordering when segment numbers reach 10 and above.
    return liver[0], sorted(tumors), {str(n): name for n, name in labels.items()}


def group_value(seg, frame, sequence_name):
    sequence = getattr(frame, sequence_name, None)
    if sequence is None:
        shared = getattr(seg, "SharedFunctionalGroupsSequence", [])
        sequence = getattr(shared[0], sequence_name, None) if len(shared) == 1 else None
    check(sequence is not None and len(sequence) == 1, "Missing/ambiguous SEG geometry: " + sequence_name)
    return sequence[0]


def verify_seg_geometry(seg, headers):
    by_uid = {str(ds.SOPInstanceUID): ds for ds in headers}
    first = headers[0]
    check(str(seg.PatientID) == str(first.PatientID) and str(seg.StudyInstanceUID) == str(first.StudyInstanceUID), "SEG patient/study differs from CT")
    check(str(seg.FrameOfReferenceUID) == str(first.FrameOfReferenceUID), "SEG frame of reference differs from CT")
    check((int(seg.Rows), int(seg.Columns)) == (int(first.Rows), int(first.Columns)), "Cropped/shifted SEG frames require a separately validated mapping")
    check(str(seg.SegmentationType) == "BINARY", "Only binary expert DICOM-SEG is supported")
    frames = list(seg.PerFrameFunctionalGroupsSequence)
    check(len(frames) == int(seg.NumberOfFrames), "SEG functional-group/frame count mismatch")
    seen = set()
    for fg in frames:
        derivations = getattr(fg, "DerivationImageSequence", [])
        refs = [str(src.ReferencedSOPInstanceUID) for derivation in derivations for src in getattr(derivation, "SourceImageSequence", [])]
        check(len(refs) == 1 and refs[0] in by_uid, "SEG frame must reference exactly one included CT SOP instance")
        ds = by_uid[refs[0]]
        position = group_value(seg, fg, "PlanePositionSequence").ImagePositionPatient
        orientation = group_value(seg, fg, "PlaneOrientationSequence").ImageOrientationPatient
        measures = group_value(seg, fg, "PixelMeasuresSequence")
        check(np.allclose(position, ds.ImagePositionPatient, atol=.001, rtol=0), "SEG/CT image positions differ")
        check(np.allclose(orientation, ds.ImageOrientationPatient, atol=1e-4, rtol=0), "SEG/CT image orientation differs")
        check(np.allclose(measures.PixelSpacing, ds.PixelSpacing, atol=1e-5, rtol=0), "SEG/CT pixel spacing differs")
        identity = (refs[0], int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber))
        check(identity not in seen, "Multiple SEG frames reference the same CT slice and segment")
        seen.add(identity)
    check(seen, "Empty SEG reference list")
    return {"verified_frames": len(frames), "source_instances_referenced": len({uid for uid, _ in seen}),
        "spatial_correspondence_independently_verified": True,
        "missing_source_frames": "Empty frames omitted by binary SEG are filled with zeros after exact SOP/geometry checks"}


def convert_patient(files, expected, output):
    import pydicom
    import highdicom as hd
    import nibabel as nib
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    headers, paths, seg_paths, records = [], [], [], []
    for path in sorted(Path(p) for p in files):
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        check(str(ds.PatientID) == expected["patient_id"], "Downloaded file belongs to a different patient")
        uid, modality = str(ds.SeriesInstanceUID), str(ds.Modality)
        if uid == expected["ct_series_uid"] and modality == "CT":
            headers.append(ds)
            paths.append(path)
        elif uid == expected["seg_series_uid"] and modality == "SEG":
            seg_paths.append(path)
        else:
            raise GeometryError("Unexpected downloaded series/modality")
        records.append({"filename": path.name, "series_uid": uid, "sop_uid": str(ds.SOPInstanceUID), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    check(len(headers) == expected["ct_instances"] and len(seg_paths) == expected["seg_instances"] == 1, "Incomplete or ambiguous downloaded CT/SEG instances")
    order, affine = ct_geometry(headers)
    headers, paths = [headers[i] for i in order], [paths[i] for i in order]
    check(str(headers[0].StudyInstanceUID) == expected["study_uid"], "Downloaded study differs from the frozen metadata")
    shape = (int(headers[0].Columns), int(headers[0].Rows), len(headers))
    image = np.empty(shape, np.float32)
    for z, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        check(hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept") and not hasattr(ds, "ModalityLUTSequence"), "CT requires explicit linear HU scaling")
        check(str(getattr(ds, "RescaleType", "HU")).upper() == "HU", "Unexpected CT intensity units")
        slope, intercept = float(ds.RescaleSlope), float(ds.RescaleIntercept)
        check(np.isfinite([slope, intercept]).all() and slope != 0, "Invalid HU scaling")
        image[:, :, z] = ds.pixel_array.T.astype(np.float32) * slope + intercept
    check(np.isfinite(image).all(), "Nonfinite CT values")
    seg = hd.seg.segread(seg_paths[0])
    geometry = verify_seg_geometry(seg, headers)
    sources = seg.get_source_image_uids()
    check(sources and all(str(series) == expected["ct_series_uid"] and str(study) == expected["study_uid"]
                          and str(sop) in {str(ds.SOPInstanceUID) for ds in headers} for study, series, sop in sources), "SEG refers to a different source series")
    liver_number, tumor_numbers, labels = segment_mapping(seg.SegmentSequence)
    uids = [str(ds.SOPInstanceUID) for ds in headers]
    def segment(number):
        # The geometry has just been checked independently for every SEG frame.
        # Some original converters omit SpatialLocationsPreserved metadata;
        # it is safe to ignore that flag only after these exact-grid checks.
        try:
            pixels = seg.get_pixels_by_source_instance(source_sop_instance_uids=uids,
                segment_numbers=[number], combine_segments=False, ignore_spatial_locations=True,
                assert_missing_frames_are_empty=True, dtype=np.uint8)
        except RuntimeError as error:
            raise GeometryError("Unsupported SEG-to-source-instance mapping: " + str(error)) from error
        check(pixels.shape == (len(headers), shape[1], shape[0], 1) and np.isin(pixels, [0, 1]).all(), "Invalid binary source-aligned SEG array")
        return np.transpose(pixels[..., 0], (2, 1, 0)).astype(bool)
    liver = segment(liver_number)
    tumor = np.zeros(shape, bool)
    for number in tumor_numbers:
        tumor |= segment(number)
    check(liver.any() and tumor.any(), "Declared liver/tumor reference is empty; do not assume a negative case")
    outside = int(np.count_nonzero(tumor & ~liver))
    label = (liver | tumor).astype(np.uint8)
    label[tumor] = 2
    for name, array in (("image.nii.gz", image), ("reference.nii.gz", label)):
        obj = nib.Nifti1Image(array, affine)
        obj.header.set_xyzt_units("mm")
        obj.set_qform(affine, code=1)
        obj.set_sform(affine, code=1)
        nib.save(obj, output / name)
    record = {**expected, "shape_native": list(shape), "affine_native_ras": affine.tolist(),
        "segment_labels": labels, "liver_segment": liver_number, "tumor_segments": tumor_numbers,
        "tumor_voxels_outside_liver_segment_before_union": outside, "geometry_checks": geometry,
        "dicom_files": records, "image_sha256": sha256_file(output / "image.nii.gz"),
        "reference_sha256": sha256_file(output / "reference.nii.gz")}
    json_write(output / "conversion.json", record)
    return record


def write_conversion_diagnostic(ct, label, spacing, path):
    """CT/reference alignment display; never label reference masks as predictions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .report import overlay_image
    z = int(np.argmax(np.count_nonzero(label == 2, axis=(0, 1))))
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.7), constrained_layout=True)
    for ax, mask, title in zip(axes, (None, label[:, :, z]), ("CT: geometry QC only", "Expert reference: no model prediction")):
        ax.imshow(overlay_image(ct[:, :, z], mask), aspect=float(spacing[1] / spacing[0]))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Converted CT/reference alignment before model inference", fontsize=10)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
