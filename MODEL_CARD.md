# Evaluated V2 model

## Intended use and model

A research segmentation model for a single contrast-enhanced abdominal CT phase.
It predicts background (0), liver parenchyma (1), and tumor (2), with whole liver defined
as labels 1 or 2. It is not a tumor classifier or a clinical decision system.

This implementation is inspired by the supplied review/proposal. It uses two coupled
2.5D ResNet34 attention U-Nets, not the paper's complete proposed 3D cascade.
Five neighboring slices supply physical z context. The V1 locator operates at 320 pixels;
the V2 refinement uses a predicted-liver ROI at 448 pixels. Images use HU [-100,400].
ROI context is 20 mm with a 5 mm predicted-liver gate.

## Frozen artifact identity

- V2 best.pt: 26acb806ebaf484591682fea0c5521f25b32cbce36ca99924a5e7a353683eb1a
- Locator stage1.pt: 3f61878217adc3c03d16e8bdfcb29daca48649eba98afa4b12afd0f7971f7719
- V2 selected checkpoint: epoch 32, step 8000 of 10000.
- Voxel threshold: 0.50. Whole-component peak seed confidence: 0.90.
- No test-time averaging, no minimum lesion-size deletion.
- Calibration identity: d90b6e6645d1cdaee7e29e49686ffd1dbe4607f1f59dac3a7278dd784e84e88a

Keep all three inference files together in models/. Weight files and the configuration
retain their original bytes, including historical status text written before external
evaluation. model_card.json and this document describe the subsequent completed evaluation.

## Development data

MSD Task03 Liver / LiTS: 131 labeled CT volumes, frozen as 90 train, 20 validation,
21 original internal test patients. MSD and LiTS are the same source pool; IRCAD is
not counted as an independent test pool. V1 used ImageNet encoder initialization.
V2 initialized from the selected V1 checkpoint, with fresh optimizer state.

V1: 60 epochs / 12000 steps / 3.29 hours on T4; selected epoch 44.
V2: 40 epochs / 10000 steps / 1.57 hours on T4; selected epoch 32.
Six fixed confidence configurations were compared on the 20 validation patients;
0.50 / 0.90 passed the predeclared guards and minimized false positives.

Validation after calibration: liver Dice 95.29%, tumor Dice 75.13%, small detection
21/35, lesion F1 70.19%, FP/patient 3.75. These are repeatedly used development patients.
V1's original internal-test tumor Dice was only 48.44%; that test is now exposed.

## External evaluation

Independent institutional source: TCIA Colorectal-Liver-Metastases, accessed through IDC,
using original expert segmentations rather than automated analysis annotations.
Thirty patients were selected deterministically from metadata before pixel access;
30 were eligible and evaluated, with no exclusions or replacements. All have tumors.
All model weights and settings were fixed before external scoring.

| Metric | Frozen V1 | Frozen V2 |
| --- | ---: | ---: |
| Mean patient liver Dice | 94.21% | 94.22% |
| Mean patient tumor Dice | 55.73% | 63.86% |
| Overall lesions detected | 50/78 | 62/78 |
| Sub-10-mm lesions detected | 9/21 | 13/21 |
| Lesion precision | 29.59% | 43.66% |
| Lesion F1 | 40.49% | 56.36% |
| False-positive lesions/patient | 3.97 | 2.67 |

V2 tumor Dice patient-bootstrap 95% interval: 54.84%-72.81%.
Paired V2 minus V1 mean improvement: +8.13 percentage points, bootstrap interval
+3.72 to +13.21 points. Median V2 tumor Dice is 76.40% and pooled voxel Dice 83.80%;
neither replaces the primary 63.86% mean-patient score.

## Limitations and verification

Eight of 21 small lesions remain missed. One external patient has zero tumor Dice
and another below 0.1.
Lesion precision remains limited. Size strata use maximum axis-aligned reference
bounding-box extent, not clinical RECIST measurement. Lesion matching is one-to-one,
IoU >= 0.1, using 26-connectivity.

This is a 30-patient single-institution metastatic cohort, not the full 197-patient
collection, multicentre validation, HCC evaluation or healthy-negative specificity study.
Institutional provenance and reported voxel fingerprints were checked; they do not
exclude every conceivable transformed duplicate.

All 60 external predictions were independently rescored against 30 returned references.
Raw DICOM objects were not returned for complete local reconversion. A known historical
integer-key JSON metadata hashing issue is documented without rewriting original hashes.
The exact executed notebook snapshot is preserved separately from the corrected converter.

Fresh CPU inference on the first prespecified CT passed native-grid export and
CPU/GPU mask parity (tumor Dice 99.95%). This is a software check, not independent
evidence of clinical accuracy. See the [external review](docs/results/CRLM_V2/REVIEW.md).
