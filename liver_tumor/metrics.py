"""Patient metrics; tumor-negative cases never inflate positive-case tumor Dice."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

CONNECTIVITY = ndimage.generate_binary_structure(3, 3)  # 26-connected lesions


def binary_scores(pred, true):
    p, g = np.asarray(pred, bool), np.asarray(true, bool)
    tp = int(np.count_nonzero(p & g))
    npred, ntrue = int(p.sum()), int(g.sum())
    return {"dice": (2 * tp / (npred + ntrue)) if npred + ntrue else None,
            "iou": tp / (npred + ntrue - tp) if npred + ntrue else None,
            "precision": tp / npred if npred else (0.0 if ntrue else None),
            "recall": tp / ntrue if ntrue else None,
            "pred_voxels": npred, "true_voxels": ntrue, "true_positive_voxels": tp,
            "absolute_relative_volume_error": abs(npred - ntrue) / ntrue if ntrue else None}


def lesion_scores(pred, true, spacing, min_iou=0.1, include_matches=False):
    p, pn = ndimage.label(pred, CONNECTIVITY)
    g, gn = ndimage.label(true, CONNECTIVITY)
    matches = []
    if pn and gn:
        psize = np.bincount(p.ravel(), minlength=pn + 1)[1:]
        gsize = np.bincount(g.ravel(), minlength=gn + 1)[1:]
        both = (p > 0) & (g > 0)
        # Compact object counts, rather than a joint histogram over every voxel.
        codes, counts = np.unique(p[both].astype(np.int64) * (gn + 1) + g[both], return_counts=True)
        intersection = np.zeros((pn, gn), dtype=np.float64)
        for code, count in zip(codes, counts):
            intersection[code // (gn + 1) - 1, code % (gn + 1) - 1] = count
        iou = intersection / (psize[:, None] + gsize[None, :] - intersection)
        # Maximize number of eligible matches first, then their overlap.
        score = (iou >= min_iou) * (min(pn, gn) + 1) + iou
        rows, cols = linear_sum_assignment(-score)
        matches = [(int(a), int(b)) for a, b in zip(rows, cols) if iou[a, b] >= min_iou]
    matched = {b + 1 for _, b in matches}
    strata = {"lt10mm": {"total": 0, "detected": 0}, "10to30mm": {"total": 0, "detected": 0},
              "gt30mm": {"total": 0, "detected": 0}}
    instances = []
    for idx, box in enumerate(ndimage.find_objects(g), 1):
        # Maximum axis-aligned bounding-box extent; not a clinical RECIST diameter.
        diameter = max((s.stop - s.start) * float(step) for s, step in zip(box, spacing))
        key = "lt10mm" if diameter < 10 else "10to30mm" if diameter <= 30 else "gt30mm"
        strata[key]["total"] += 1
        strata[key]["detected"] += int(idx in matched)
        if include_matches:
            instances.append({"reference_component": idx, "diameter_mm": diameter,
                              "size_stratum": key, "detected": idx in matched})
    tp = len(matches)
    result = {"true_lesions": gn, "pred_lesions": pn, "matched": tp, "false_positives": pn - tp,
            "false_negatives": gn - tp, "sensitivity": tp / gn if gn else None,
            "precision": tp / pn if pn else (0.0 if gn else None),
            "f1": 2 * tp / (pn + gn) if pn + gn else None, "size_strata": strata}
    if include_matches:
        result["reference_instances"] = instances
    return result


def surface_scores(pred, true, spacing):
    if not np.any(pred) or not np.any(true):
        return {"hd95_mm": None, "assd_mm": None, "surface_status": "empty_mask"}
    ps = pred & ~ndimage.binary_erosion(pred)
    gs = true & ~ndimage.binary_erosion(true)
    a = ndimage.distance_transform_edt(~gs, sampling=spacing)[ps]
    b = ndimage.distance_transform_edt(~ps, sampling=spacing)[gs]
    return {"hd95_mm": float(max(np.percentile(a, 95), np.percentile(b, 95))),
            "assd_mm": float((a.sum() + b.sum()) / (len(a) + len(b))), "surface_status": "ok"}


def case_metrics(pred, true, spacing, surfaces=False, lesion_details=False):
    if pred.shape != true.shape:
        raise ValueError("Prediction/reference shapes differ")
    result = {"liver": binary_scores(pred > 0, true > 0), "tumor": binary_scores(pred == 2, true == 2),
            "lesions": lesion_scores(pred == 2, true == 2, spacing, include_matches=lesion_details)}
    if surfaces:
        for name, p, g in [("liver", pred > 0, true > 0), ("tumor", pred == 2, true == 2)]:
            result[name].update(surface_scores(p, g, spacing))
    return result


def summarize(cases, bootstrap=1000):
    if not cases:
        raise ValueError("Cannot summarize zero cases")
    rng = np.random.default_rng(2026)
    result = {"n_cases": len(cases), "n_tumor_positive": sum(c["tumor"]["true_voxels"] > 0 for c in cases)}
    for name in ("liver", "tumor"):
        vals = np.array([c[name]["dice"] for c in cases if c[name]["true_voxels"] > 0], float)
        interval = None
        if len(vals) >= 2 and bootstrap:
            means = [float(rng.choice(vals, len(vals), replace=True).mean()) for _ in range(bootstrap)]
            interval = [float(x) for x in np.percentile(means, [2.5, 97.5])]
        result[name + "_positive_case_dice"] = {"n": len(vals), "mean": float(vals.mean()) if len(vals) else None,
            "median": float(np.median(vals)) if len(vals) else None, "bootstrap95": interval}
        tp_vox = sum(c[name]["true_positive_voxels"] for c in cases)
        predicted = sum(c[name]["pred_voxels"] for c in cases)
        reference = sum(c[name]["true_voxels"] for c in cases)
        result[name + "_global"] = {"dice": 2 * tp_vox / (predicted + reference) if predicted + reference else None,
            "precision": tp_vox / predicted if predicted else None,
            "recall": tp_vox / reference if reference else None}
    tp = sum(c["lesions"]["matched"] for c in cases)
    gt = sum(c["lesions"]["true_lesions"] for c in cases)
    pp = sum(c["lesions"]["pred_lesions"] for c in cases)
    result["lesion_sensitivity"] = tp / gt if gt else None
    result["lesion_precision"] = tp / pp if pp else None
    result["lesion_f1"] = 2 * tp / (gt + pp) if gt + pp else None
    result["false_positive_lesions_per_patient"] = (pp - tp) / len(cases)
    result["size_strata"] = {k: {field: sum(c["lesions"]["size_strata"][k][field] for c in cases)
        for field in ("total", "detected")} for k in ("lt10mm", "10to30mm", "gt30mm")}
    for s in result["size_strata"].values():
        s["sensitivity"] = s["detected"] / s["total"] if s["total"] else None
    result["conventions"] = {"lesion_connectivity": 26, "matching": "one-to-one IoU >= 0.1",
        "size": "max axis-aligned bbox extent in mm", "negative_tumor_cases": "excluded from primary tumor Dice, included in FP counts",
        "surface": "max(directed 95th percentiles); pooled voxel surface ASSD; undefined for empty masks"}
    return result


def volumetry(mask, affine):
    mm3 = abs(float(np.linalg.det(np.asarray(affine)[:3, :3])))
    labels, count = ndimage.label(mask == 2, CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    liver_ml = float(np.count_nonzero(mask) * mm3 / 1000)
    tumor_ml = float(sizes.sum() * mm3 / 1000)
    return {"liver_ml": liver_ml, "tumor_ml": tumor_ml, "lesion_count": count,
            "tumor_burden_percent": 100 * tumor_ml / liver_ml if liver_ml else None,
            "lesions": [{"id": i + 1, "volume_ml": float(n * mm3 / 1000)} for i, n in enumerate(sizes)]}
