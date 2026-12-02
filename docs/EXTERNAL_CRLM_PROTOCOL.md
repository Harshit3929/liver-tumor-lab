# Frozen external CRLM evaluation

Declared 2026-11-30, after selecting the V2 candidate and before acquiring/scoring this external cohort. No external results have been obtained locally.

## Dataset and provenance

Use original CT images and expert DICOM-SEG annotations from [TCIA Colorectal-Liver-Metastases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/), DOI [10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03), CC BY 4.0. The published collection contains 197 patients, preoperative portal-venous CT, and liver/tumor segmentations. Its institutional source is MSKCC. The [LiTS contributor list](https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/) does not include MSKCC; IRCAD is not substituted because its data overlap with LiTS.

Acquire through [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/collections/colorectal_liver_metastases/). Filter both metadata and downloads to original data: `analysis_result_id IS NULL` / `analysis_results="exclude"`. Additional automated analysis annotations in IDC must not become reference truth. Save release/version, series metadata, UIDs, source file hashes and attribution. Publisher-supplied raw-image checksums are not claimed; local SHA-256 values record provenance.

Compare canonical HU-voxel hashes against all 131 original MSD/LiTS images and within this external sample. This detects exact image copies despite gzip/header differences. It does not prove absence of every resampled/cropped duplicate. Published institutional provenance and exact-image checks are recorded separately.

## Patient sampling and exclusions before prediction

- Default sample: 30 patients from original collection CT/SEG metadata.
- Sort by SHA-256 of `crlm-confirm-v2-20261130:<PatientID>` and take the first 30. No lesion sizes or model outcomes enter the selection.
- Save `cohort_pre_pixel_lock.json` and full metadata before downloading clinical pixel data.
- Require one unambiguous original CT and SEG series with the same study, complete expected instance counts, and exact referenced CT SOP correspondence.
- Geometry and annotation QC occurs for the entire selected sample before any prediction is scored. At least 80% (24 of 30) must pass. Do not replace excluded patients; report every selected/excluded/evaluated count and reason.
- Transport/download failures stop the job; they are not patient exclusions. Missing tumor annotations are not labeled negative. This source comprises patients with visible CRLM, so healthy-negative specificity is outside scope.

Changing the sample or settings after observing outcomes creates a new development experiment, not a continuation of this confirmatory protocol.

## DICOM conversion

Conversion follows [DICOM image-plane geometry](https://dicom.nema.org/medical/dicom/Final/cp137_ft.pdf) and the documented [highdicom source-instance mapping](https://highdicom.readthedocs.io/en/stable/seg.html).

CT slices are ordered by physical position along their image-plane normal, not filenames or InstanceNumber. Check patient, study, series and frame-of-reference identity, consistent orientation/dimensions/spacing, no duplicate/missing/irregular slices, no gantry shear, and supported orthogonal geometry. Decode stored pixels with their explicit linear HU slope/intercept. The array is (column,row,slice); the affine maps the corresponding DICOM LPS coordinates to NIfTI RAS millimetres. No reference-driven crop or ad hoc resizing occurs.

For every SEG frame, independently verify its source SOP UID, position, orientation, pixel spacing, rows/columns and frame of reference against CT. Only after these exact-grid checks may the highdicom call ignore a converter's absent SpatialLocationsPreserved flag. Binary SEG omissions are interpreted as empty frames using referenced-instance mapping. Cropped/mismatched/multiframe/unsupported data are excluded with a pre-inference QC record instead of guessed alignment.

Map the single literal `Liver` segment and the union of `Tumor`/`Tumor_n` segments to labels 0/1/2. Whole liver includes the tumor union; Tumor overrides parenchyma. `Liver_Remnant`, veins and other structures are not substitutes for whole liver. Preserve source segment descriptions and any tumor voxels outside the original Liver segment before union.

Converted references are exported. QC PNGs explicitly show CT and expert references, not model predictions. Example CTs are taken only from the first two predetermined metadata pairs when they pass QC, never chosen for model performance.

## Frozen models and scoring

Candidate: V2 epoch-32 weights SHA-256 `26acb806ebaf484591682fea0c5521f25b32cbce36ca99924a5e7a353683eb1a`, paired with V1 locator `3f61878217adc3c03d16e8bdfcb29daca48649eba98afa4b12afd0f7971f7719`. Voxel threshold 0.50, component seed 0.90, no flip averaging, no minimum-volume deletion. Calibration identity: `d90b6e6645d1cdaee7e29e49686ffd1dbe4607f1f59dac3a7278dd784e84e88a`.

Control: historical V1 epoch-44 weights (the same locator file), threshold 0.35, no flip averaging, no component deletion. This compares complete frozen pipelines, not an isolated architecture ablation. Both arms use exactly the same eligible external patients.

Write a model/cohort/code/package lock before the first prediction. Run no fitting, threshold grid, checkpoint selection, or outcome-driven exclusion. Preserve all results, including poor ones. The original exposed 21-patient V1 test partition is not downloaded or rescored by this job.

Report mean positive-patient tumor/liver Dice, pooled voxel statistics, lesion precision/recall/F1, false-positive lesions per patient, native-size strata, per-patient results, and patient bootstrap intervals. Matching remains one-to-one IoU >=0.1 with 26-connected components; lesion size is maximum physical axis-aligned bounding-box extent, not clinical RECIST diameter. Report the paired patient-level Dice difference and its bootstrap interval. The source has no healthy-negative control group.

Existing project aspirations are recorded before scoring: liver Dice >=0.95, tumor Dice >=0.70, small-lesion recall >=0.60 if assessable, and FP/patient <=4. These are descriptive project goals, not clinical acceptance criteria. They never select/change settings. If the external result misses a goal, report it without tuning against these patients.

## Kaggle execution and saved output

Import `notebooks/kaggle_external_crlm_v2.ipynb`, attach **results_config_v2.zip or its selected inference_bundle.zip**, enable NVIDIA GPU and Internet, and Save & Run All. Do not use the older uncalibrated results_of_v2.zip. No separate dataset input is required.

Pinned optional packages: highdicom 0.29.0 and idc-index 0.13.5; preserve Kaggle's matched torch/torchvision. Their API/release availability was checked in [official IDC documentation](https://idc-index.readthedocs.io/en/stable/api/idc_index.html), [IDC package release](https://pypi.org/project/idc-index/0.13.5/) and [highdicom package release](https://pypi.org/project/highdicom/). Live IDC acquisition and the real DICOM-library smoke cannot be executed in the restricted local environment; the notebook runs that smoke before clinical downloads. Local tests cover geometry, frame/UID matching, sampling, original-annotation filtering, frozen settings, ZIP input, failure handling, lock-before-score, and resume control.

The notebook caps selected downloads at 6 GiB, uses a six-hour overall budget with writing headroom, and allows at most three hours for inference/comparison. Checks occur between patients; these limits are not measured runtime estimates or a hard interruption within an ongoing library download/prediction.

```text
liver_external_crlm_v2/
  source_identity.json
  environment.json
  cohort_pre_pixel_lock.json
  original_collection_metadata.json
  frozen_external_manifest.json
  external_test_lock.json
  frozen_candidate.json
  conversion/*.json
  conversion_diagnostics/*.png
  exclusions.json
  references/*.nii.gz
  example_cts/*.nii.gz
  v1_control/cases/*.json
  v1_control/patients/<id>/segmentation.nii.gz
  v1_control/summary.json
  candidate/cases/*.json
  candidate/patients/<id>/segmentation.nii.gz
  candidate/summary.json
  external_results.json
  progress.json
  dataset_attribution.json
  viewer_dependencies/  # optional universal nibabel wheel + checksum
```

Return the complete output ZIP. Reference masks and both sets of predictions permit independent local voxel/lesion rescoring, addressing the earlier missing references. Model weights are unchanged and need not be duplicated in this output.

For continuation, attach the same frozen model plus the complete prior external output directory/ZIP. The notebook restores only known artifacts and requires matching source/package/cohort/model settings. Scratch CTs may need reacquisition/reconversion. Completed prediction hashes/metrics are checked before reuse. No final external summary is issued for a partial cohort. This is a limited independent-source sample, not a full 197-patient, multicentre, HCC or clinical validation claim.

## Completed outcome and audit (2026-11-30)

All 30 selected patients passed QC with no replacements. Frozen V2 mean tumor Dice is 63.86%, mean liver Dice 94.22%, small detection 13/21, and FP/patient 2.67. V1 scored 55.73% tumor Dice, 9/21 small detections, and 3.97 FP/patient on the same patients. Candidate small-recall/FP targets pass; mean liver/tumor Dice targets fail. All 60 predictions were independently rescored against all 30 returned references locally, reproducing case metrics and summaries. The source and frozen settings remain preserved; this cohort will not be used to choose new settings.

The original source hashed integer segment-number metadata keys before JSON converted them to strings. The auditor restored only those original key types and reproduced the locked manifest hash exactly, without rewriting it. Future converter metadata uses strings before hashing. The completed notebook preserves the actual evaluated source; the current rebuilt notebook includes the metadata round-trip correction. Full results and limits: [verified external review](results/CRLM_V2/REVIEW.md).
