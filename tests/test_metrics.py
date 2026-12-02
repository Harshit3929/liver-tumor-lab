import numpy as np
import pytest

from liver_tumor.metrics import binary_scores, case_metrics, lesion_scores, summarize, surface_scores, volumetry


def test_missing_tumor_is_zero_and_negatives_do_not_inflate_mean():
    empty = np.zeros((12, 12, 12), dtype=np.uint8)
    true = empty.copy()
    true[2:5, 2:5, 2:5] = 2
    missed = case_metrics(empty, true, (1, 1, 1))
    negative = case_metrics(empty, empty, (1, 1, 1))
    result = summarize([missed, negative])
    assert missed["tumor"]["dice"] == 0
    assert negative["tumor"]["dice"] is None
    assert result["tumor_positive_case_dice"]["mean"] == 0
    assert result["tumor_positive_case_dice"]["n"] == 1


def test_lesions_match_one_to_one_and_count_false_positive():
    true = np.zeros((24, 24, 24), bool)
    true[2:5, 2:5, 2:5] = True
    true[14:17, 14:17, 14:17] = True
    pred = true.copy()
    pred[20:22, 2:4, 2:4] = True
    result = lesion_scores(pred, true, (1, 1, 2))
    assert result["matched"] == 2
    assert result["false_positives"] == 1
    assert result["size_strata"]["lt10mm"]["total"] == 2
    assert result["precision"] == pytest.approx(2 / 3)


def test_merged_prediction_cannot_detect_two_true_lesions():
    true = np.zeros((16, 16, 16), bool)
    true[2:5, 2:5, 2:5] = True
    true[8:11, 2:5, 2:5] = True
    pred = true.copy()
    pred[5:8, 2:5, 2:5] = True
    result = lesion_scores(pred, true, (1, 1, 1))
    assert result["matched"] == 1
    assert result["false_negatives"] == 1


def test_volumes_use_affine_determinant_and_include_tumor_in_liver():
    labels = np.zeros((5, 5, 5), np.uint8)
    labels[0:2] = 1
    labels[2] = 2
    affine = np.diag([2, 3, 4, 1])
    result = volumetry(labels, affine)
    assert result["tumor_ml"] == pytest.approx(25 * 24 / 1000)
    assert result["liver_ml"] == pytest.approx(75 * 24 / 1000)
    assert result["tumor_burden_percent"] == pytest.approx(100 / 3)


def test_surface_distance_uses_physical_spacing_and_empty_is_explicit():
    a = np.zeros((8, 8, 8), bool)
    b = a.copy()
    a[2, 3, 3], b[3, 3, 3] = True, True
    assert surface_scores(a, b, (2, 1, 1))["hd95_mm"] == pytest.approx(2)
    assert surface_scores(a, np.zeros_like(a), (1, 1, 1))["surface_status"] == "empty_mask"
