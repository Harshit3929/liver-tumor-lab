# V2 fixed validation-only false-positive search

This protocol is declared before observing the six-setting results. It uses the audited V2 epoch-32 checkpoint unchanged. It is threshold/connected-component confidence selection, not new training or proof of statistically calibrated probabilities.

V2's current development baseline is 75.04% mean positive-patient tumor Dice, 22/35 detected sub-10-mm lesions, 114/134 detected lesions overall, 56.44% lesion F1, and 7.80 false-positive components per patient. The original V1 internal test is exposed and is excluded from this job.

## Fixed search and candidate inference

Use the original 20 validation patients (18 tumor-positive). Fetch only those raw CT/annotation pairs. Keep the frozen ROI manifest, original image/label hashes, epoch-32 best.pt, and paired stage1.pt unchanged. Use the saved predicted locator masks from the complete V2 output to reproduce exactly the original validation crops/gates.

Compare six settings: tumor voxel threshold 0.50 or 0.60, each with component seed threshold disabled, 0.80, or 0.90. Flip averaging is off; minimum component volume is zero. No additional architecture, crop, HU-window, or reference-dependent input change is introduced.

Interpolate softmax output to the native ROI grid exactly as V2 did, retaining float32 precision. Tumor candidates must lie within the fine model's predicted organ and the frozen predicted-liver gate. With the seed requirement enabled, retain a 26-connected candidate component only if at least one voxel within that same component exceeds the seed threshold. A seed outside the gate cannot retain an interior weak component. No lesion is deleted solely because it is small; even a strong single-voxel component remains eligible. Whether this reduces actual false positives is unmeasured until the job finishes.

The exact original 0.50/no-seed masks must reproduce every saved V2 best-checkpoint patient metric and the full validation summary. Encoded ROI arrays and gates must match frozen hashes. Any mismatch stops the job before candidate selection.

## Acceptance guards and selection

A candidate is eligible only if every condition passes:

- Retain at least 21 of the **same 22 reference small lesions** detected by original V2. Gaining a different lesion cannot hide losing an original detection.
- Retain at least 110 of the **same 114 reference lesions** detected overall.
- Do not lose more than one small detection or four total detections in aggregate either.
- Mean positive-patient tumor Dice must be at least V2 baseline minus 0.02, approximately 73.04%.
- Lesion F1 must not decrease below the exact original V2 value.
- False-positive components must fall by at least 25%, to at most 5.85 per patient.

Select the eligible candidate with the lowest false positives/patient, then highest lesion F1, then highest tumor Dice. Exact ties retain the declared order (0.50 before 0.60; disabled seed before 0.80 before 0.90). The stronger target is at most 4 false-positive components/patient and is reported separately from passing the minimum gate.

If no candidate passes, retain original V2 settings and record the failed search. Do not silently relax guards or add more settings based on results. All six results and exact lost reference-component identities are retained. Partial cohorts cannot select a candidate.

## Kaggle handoff

Import `notebooks/kaggle_calibrate_roi_v2.ipynb` into a new GPU notebook. Attach **the complete results_of_v2.zip**, or the complete saved V2 output. Do not attach only inference_bundle.zip: it omits the frozen coarse predictions and patient reports. Leave INPUT_RUN and SOURCE_ROOT blank for automatic discovery/acquisition. Enable NVIDIA GPU and Internet, then Save & Run All.

There is no training phase. Each validation CT is inferred once and its native-grid float32 fields are shared by all six settings. The calibration/export phase has a configurable three-hour cap, further constrained by the notebook's five-hour total budget. These are safety budgets, not measured runtime estimates. GPU quota must also cover setup. The exact duration is not yet measured.

Completed per-case work and scratch probabilities are reused when rerunning the cell in the same session. If scratch fields disappear, they are recreated rather than silently exporting from missing probabilities. A new session needs reacquisition/recomputation; do not claim zero-cost continuation. Preserve the exact source snapshot and settings.

## Saved output and local inference

```text
liver_roi_v2_fp/
  source_identity.json
  protocol.json
  frozen_roi_manifest.json
  original_v2_best_validation.json
  progress.json
  selection.json
  candidates/<variant>/cases/*.json
  candidates/<variant>/summary.json
  baseline/predictions/*.nii.gz
  baseline/diagnostics/*.png
  selected/cases/*.json
  selected/summary.json
  selected/predictions/*.nii.gz
  selected/diagnostics/*.png
  model/best.pt
  model/stage1.pt
  model/inference_config.json
  inference_bundle.zip
```

Download the **complete output ZIP** for review. It now includes complete native-grid baseline and selected 3D masks, addressing the previous run's missing fine-stage prediction exports. Selected masks are reconstructed and rescored before export; they must match the chosen candidate's patient reports. The compact inference bundle is for model transfer, not the full review record.

The local viewer/CLI reads the saved component seed threshold and dispatches through the same confidence rule. Keep both models and inference_config.json together. A seed setting on a V1 model is rejected, and adding flip averaging to seeded V2 inference is rejected because it was not part of this declared search. Existing V1 and original V2 checkpoints/settings remain separately available.

Validation has already been used repeatedly for model and threshold decisions. Any apparent improvement here is a development result. Freeze a candidate before a separate confirmatory cohort; reuse of the original V1 test patients must be labeled exploratory.

## Measured outcome (2026-11-30)

The fixed search selected voxel threshold 0.50 / component seed confidence 0.90. Validation FP/patient fell from 7.80 to 3.75 (51.92% reduction), tumor Dice changed from 75.04% to 75.13%, and small detections changed from 22/35 to 21/35. Exactly one original small reference detection was lost (liver_78#7); the 0.80 seed alternative retains all 22 at 4.50 FP/patient. All declared guards and the stronger <=4 FP target pass for the selected candidate. Source, selection, 140 reports, and 40 exported masks were audited. The original search and guards above remain unchanged. The frozen candidate was later evaluated on the [independent CRLM cohort](results/CRLM_V2/REVIEW.md).
