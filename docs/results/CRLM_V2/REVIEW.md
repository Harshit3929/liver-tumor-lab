# Frozen external CRLM results

All 30 metadata-selected external patients passed pre-inference QC and were evaluated, without exclusions or replacements. V2 improves all main point metrics over the frozen V1 control. The prespecified mean tumor Dice 0.70 and liver Dice 0.95 goals are not met.

Received results_crlm_v2.zip; extracted into runs/external_run_CRLM_V2/liver_external_crlm_v2. Inference/scoring took 11.03 minutes on the recorded Tesla T4, excluding setup, downloading and conversion.

| Same 30 external patients | Frozen V1 | Frozen V2 |
| --- | ---: | ---: |
| Mean liver Dice | 94.21% | 94.22% |
| Mean tumor Dice | 55.73% | 63.86% |
| Lesion sensitivity | 64.10% | 79.49% |
| Lesion precision | 29.59% | 43.66% |
| Lesion F1 | 40.49% | 56.36% |
| <10 mm lesions detected | 9/21 (42.86%) | 13/21 (61.90%) |
| 10-30 mm lesions detected | 26/41 (63.41%) | 33/41 (80.49%) |
| >30 mm lesions detected | 15/16 (93.75%) | 16/16 (100.00%) |
| False-positive lesions/patient | 3.97 | 2.67 |

The primary V2 mean-patient tumor Dice is **63.86%**, with a 95% patient-bootstrap interval of 54.84%-72.81%. Paired improvement over V1 is 8.13 percentage points (paired bootstrap interval 3.72-13.21 points). 24 patients improved and 5 worsened.

Secondary statistics: median V2 tumor Dice 76.40%; pooled tumor voxel Dice 83.80%. Neither replaces the primary mean-patient score. The 75.13% development score describes different patients.

## Findings

- Small-lesion matches increased from 9/21 to 13/21 on the same external references. Eight small lesions remain missed. All 16 large reference lesions were detected under the declared matching rule.
- Overall matches increased from 50/78 to 62/78, while false-positive components fell from 119 to 80. Lesion precision remains only 43.66%.
- V2 zero tumor Dice: CRLM-CT-1010. Tumor Dice below 0.1: CRLM-CT-1065, CRLM-CT-1010.
- The small-lesion-recall and FP point targets pass; mean liver/tumor Dice targets fail. No settings were changed using external outcomes.

## Independent local verification

- Reconstructed the frozen metadata-only sample using the declared hash seed; verified original expert annotation metadata and all 30 selected/scored IDs with no exclusions.
- Verified supplied source bytes, implementation fingerprint, original frozen model/settings, cohort/manifest locks and per-patient model/configuration reports.
- Loaded all 30 references and 60 predictions with nibabel. Verified geometry, units, labels and file hashes. Independently recomputed every voxel score and reference-lesion match; all case metrics, both summaries and paired bootstrap differences reproduce.
- Rechecked conversion/source-UID provenance and reported hashes against all 131 original development images. Both included CT examples match their recorded file/voxel fingerprints. Original raw DICOM objects are absent, so every original conversion cannot be repeated locally.
- Found a provenance serialization bug: the supplied converter hashed integer segment-number keys before JSON converted them to strings. Reconstructing the original integer-key representation reproduces the locked manifest hash exactly. No metadata values or stored hashes were changed. The converter now emits string metadata keys before hashing for future experiments; the completed source snapshot is preserved.
- Installed the returned nibabel 5.4.2 wheel offline after checking its SHA-256 against the saved checksum and [official PyPI release](https://pypi.org/project/nibabel/5.4.2/). Real local NIfTI scoring/viewer work is now enabled.

## Scope and handoff

This is a completed independent-source external evaluation of a prespecified 30-patient sample. It is not the full 197-patient collection, multicentre validation, HCC evaluation, healthy-negative specificity assessment or clinical deployment validation. Exact fingerprints and different published institutional provenance do not prove absence of every transformed duplicate.

Retain the evaluated V2 epoch-32 model and frozen 0.50 voxel / 0.90 seed settings, without TTA or size filtering. Original V1/V2 development and V1 internal-test results remain preserved. No additional Kaggle run is scheduled for the agreed workflow. Remaining application/report work should use these honest external measurements; further improvement would be a new development experiment with a separately protected evaluation cohort.

![Frozen external comparison](external_results.png)
