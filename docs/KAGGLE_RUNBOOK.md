# Kaggle run and recovery

## External CRLM evaluation completed

The received results_crlm_v2.zip evaluated all 30 selected patients with no exclusions. V2 mean tumor Dice is 63.86% (V1 control 55.73%), small detection 13/21 (V1 9/21), and false positives 2.67/patient (V1 3.97). This improves over V1 but misses the 70% tumor-Dice target. Reference/prediction volumes are under runs/external_run_CRLM_V2/. Use docs/results/CRLM_V2/REVIEW.md and preserve the completed source snapshot. Further Kaggle runs are not scheduled; do not retune on this external cohort to improve its reported score.

## Reproduce the frozen external experiment

The corrected notebook deduplicates saved candidate folders/ZIPs only when both model hashes and all effective inference settings agree. Different candidates still require an explicit INPUT_RUN. The initial supplied snapshot is preserved as notebooks/kaggle_external_crlm_v2_initial.ipynb (embedded source f7b0b123...). If that initial notebook stops at "Multiple frozen candidates found", set INPUT_RUN explicitly to one complete verified selected-model directory and rerun only the failed setup cell, then continue below. Keep the first configuration cell unchanged while doing this; rerunning it resets INPUT_RUN. This setup failure occurs before external cohort creation or scoring.

Import `notebooks/kaggle_external_crlm_v2.ipynb`. Attach **results_config_v2.zip** or its selected inference_bundle.zip, enable NVIDIA GPU and Internet, and Save & Run All. Leave INPUT_RUN blank. Only original expert TCIA/IDC annotations are used; automated analysis annotations are excluded. Thirty patients are selected and frozen from metadata before clinical pixels; all CT/SEG geometry and overlap checks occur before predictions. The candidate settings and historical V1 control remain fixed. See `docs/EXTERNAL_CRLM_PROTOCOL.md`.

The notebook installs and tests its new DICOM libraries before acquiring clinical data. Actual live acquisition/conversion could not be verified locally. Return the complete `liver_external_crlm_v2` ZIP with reference masks and predictions for independent rescoring. For continuation, attach the same candidate and prior external output; source/package/model/cohort identities must match. Excluded patients are never replaced, and no partial cohort produces a final score.

## V2 confidence selection completed

The received `results_config_v2.zip` selects voxel threshold 0.50 / component seed 0.90. It reduces validation false positives from 7.80 to 3.75 per patient while retaining 21 of the original 22 small detections; mean tumor Dice is 75.13%. All guards and the <=4 FP target pass. Calibration/export took 25.12 minutes plus setup/download. See `docs/results/V2_FP/REVIEW.md` and the frozen candidate record there. No additional training or test scoring occurred. Keep this candidate fixed before a separate confirmatory cohort.

## Reproduce the V2 false-positive search

Import `notebooks/kaggle_calibrate_roi_v2.ipynb`. Attach **the complete results_of_v2.zip**, not its compact inference bundle. Use an NVIDIA GPU with Internet enabled; leave input paths blank and Save & Run All. It acquires only 20 validation cases and runs no training or final test. The six-setting grid, original-lesion retention guards, and fallback are fixed in `docs/V2_FALSE_POSITIVE_PROTOCOL.md`. The notebook's configurable calibration/export cap is three hours plus setup, constrained by a five-hour overall budget; actual duration is unmeasured.

Save/download the complete `liver_roi_v2_fp` output ZIP. Return selection.json, progress.json, selected/cases, selected/predictions, and diagnostics for review. Full baseline and selected native-grid masks are now included. Same-session retries reuse completed case work/probabilities; missing scratch fields are recreated. The local viewer/CLI understands the component seed setting; keep both model weights and their inference_config.json together.

## V2 completed: review before more training

The received `results_of_v2.zip` completed all 40 epochs in 1.57 training/validation hours, selecting epoch 32. On the same validation cohort, tumor Dice rose to 75.04% and sub-10-mm detections to 22/35, while false-positive lesions rose to 7.80/patient. These are development results only. See `docs/results/V2/REVIEW.md`; retain the complete output for resume and keep `best.pt`, `stage1.pt`, and `inference_config.json` together for inference. V1's historical test result and active checkpoint are preserved.

## Reproduce or resume V2 liver-ROI fine-tuning

Import `notebooks/kaggle_train_roi_v2.ipynb` as a new notebook. Attach **one** prior result: either `results_kaggle_run_V1.zip` or `1nd run results.zip`; leave input paths blank for automatic detection. Select an NVIDIA GPU, enable Internet, then Save & Run All. TPU is unsupported. No separate raw dataset attachment is required: the notebook retrieves only the original training/validation cases.

Training is capped at 5.5 hours, with additional preparation/validation time. Reduce `TRAIN_HOURS` before starting if the displayed GPU quota is smaller; the quota must cover preparation too. The 448-pixel GPU memory pilot runs before fine-tuning. If it reports CUDA out of memory, lower `BATCH_SIZE` to 2 before starting the training cell.

Save the complete `liver_roi_v2` output. Send `development_comparison.json`, `best_validation.json`, and `progress.json`, or download the complete output ZIP and put it in this project. Small-lesion improvement has not yet been measured. See `docs/V2_ROI_EXPERIMENT.md` for the fixed development protocol and resume requirements.

## Follow-up completed: final V1 results

The received `1nd run results.zip` is the evaluation output despite its filename. It is extracted under runs/evaluation_run_V1. The frozen setting was threshold 0.35 with no flip averaging. The 21-patient internal test achieved 94.74% liver Dice and 48.44% positive-patient tumor Dice, with 7.48 false-positive lesions per patient. V1 does not meet the tumor-quality objective. Review docs/results/V1_FINAL/REVIEW.md for the verified artifacts and limitations.

The validation search did not improve sub-10-mm sensitivity on the same cohort: it remained 6/35. The separate test result, 6/21, must not be treated as an improvement over that validation percentage. Do not use these now-exposed test patients to choose further changes and call the resulting score another untouched test. The following sections preserve the original workflow/recovery instructions for reproducibility.

## V1 received and reviewed

V1 completed all 60 epochs / 12,000 steps in 3.29 training hours on a Tesla T4. Its validation-selected epoch 44 achieved 95.27% liver Dice and 69.52% tumor Dice. The final epoch's tumor Dice was 67.32%, so use best.pt. The later evaluation has now exposed the 21 test patients. Full source, manifest, and checkpoint checks are documented in `docs/results/V1/REVIEW.md`.

The next notebook is `notebooks/kaggle_evaluate_v1.ipynb`. **Add the saved Output of the V1 training notebook as an Input**; the first notebook's no-input instruction does not apply to this follow-up. The notebook finds best.pt/frozen_manifest.json, checks their expected identities, acquires only 41 validation/test scans if necessary, recreates original caches byte-for-byte, and performs a fixed four-setting validation comparison before final testing. There is no training cell. It includes NIfTI geometry and optional official-versus-fallback backbone equivalence checks.

The frozen selection is written before the final test opens. Its inference_config.json travels with best.pt so the local viewer uses the tested settings. Download `liver_evaluation_v1` when complete and keep the test results even if they miss the targets.

ZIP input is also supported in the updated evaluation notebook. Keep `results_kaggle_run_V1.zip` attached as a dataset input; the notebook locates it automatically and extracts only best.pt and frozen_manifest.json into scratch storage. For multiple inputs, INPUT_RUN can be the full ZIP path. Use the updated notebook version if the older setup cell only searched for unpacked folders. The ZIP resolver passed four focused checks and was exercised against the actual received V1 archive, including a match against the verified checkpoint SHA-256.

## Current two-day run

For the initial training job: import `notebooks/kaggle_train.ipynb`, enable GPU/Internet, and leave inputs empty if needed. That initial run is now complete; the following sections document its settings and recovery procedure.

The exact initially delivered snapshot is preserved as `notebooks/kaggle_train_v1.ipynb`. Keep using that snapshot for the run already launched and its resume. The current main notebook also includes later local reporting improvements. **Do not restart the active run merely to pick up those changes.**

The default notebook chooses an ImageNet-initialized ResNet34 encoder, 320-pixel slices, batch size 8, 200 steps per epoch, a 60-epoch maximum, and a seven-hour training-session budget. The whole job reserves time around a 10.5-hour cap. Data preparation can reduce the actual training budget. Runtime and convergence are unknown until the first real run; inspect its logs rather than assuming the maximum schedule finishes.

## What to inspect

- Setup: actual GPU name, usable VRAM, torch/torchvision versions, free scratch space.
- Acquisition: 131 paired images/masks. Indexing reads tar headers through HTTP range requests, so there can be many small requests before large-file progress starts.
- Preparation: geometry/label checks pass; expected 90/20/21 patient counts; save the frozen manifest.
- Training: finite loss, step counter advancing, latest.pt updated at least every 100 steps or five minutes, and a complete validation report after the first epoch.
- Selection: best_validation.json contains per-patient aggregate Dice and detection results. best.pt appears only after a whole validation cohort completes.
- Shutdown: progress.json indicates completed schedule, elapsed budget, or interruption. A session-budget stop is resumable, not an error or a claim of convergence.

## Common failures

| Symptom | Action |
| --- | --- |
| GPU assertion fails | Select a GPU in Kaggle notebook settings before running the acquisition/preparation cells. |
| Internet disabled / timeout | Enable Internet and rerun the failed acquisition cell. Completed members and partial downloads are reused in the same scratch session. |
| Server does not honor Range | Attach an authoritative Task03_Liver dataset with imagesTr/labelsTr and set SOURCE_ROOT. The downloader intentionally refuses an accidental full-archive response. |
| Torchvision import mismatch | Use Kaggle's original torch/torchvision pair in a fresh session. Do not independently upgrade one. Explicit compact/no-pretrained mode is the fallback. |
| ImageNet weight download fails | Retry with Internet enabled; if unavailable, explicitly choose compact/no-pretrained mode for a new run. Do not claim pretrained initialization in that run. |
| CUDA out of memory | Start a new run with batch size 4 or 2. Keep image size when feasible. Resuming with a changed batch size is intentionally rejected; record the new experiment/configuration. |
| Geometry/unit/oblique error | Send the exact case/error. Do not force array resizing or delete the case silently. A correction or documented exclusion must precede split freeze. |
| Too little session time remains | Save outputs, attach them in a new GPU session, and use the resume procedure. |
| No best.pt yet | A complete validation cohort has not finished. Continue from latest.pt; do not invent a validation result. |
| Poor tumor Dice despite high liver Dice | Inspect tumor recall/precision and examples. Continue development on validation patients; do not open or tune against test data. |

## Resume tomorrow

1. Save/download the complete previous `liver_run` output before the session disappears.
2. Attach that output as a Kaggle input to a new GPU notebook. Keep latest.pt and best.pt together.
3. Attach the same raw dataset, or let official acquisition recreate it at the same path. Scratch cache preparation may need to run again if it was not separately persisted.
4. Set `RESUME_RUN_ROOT` to the attached prior run directory. Keep encoder, pretrained flag, image size, batch size, step/epoch counts, seed, context, and other training parameters identical.
5. Run setup/preparation. Dataset identity and checksum verification must pass before resume. Do not edit identity hashes to suppress a mismatch.
6. The notebook copies run artifacts into its writable output and resumes model/optimizer/scheduler position/scaler/random states. The cosine learning-rate position derives from the saved global step.

Rerunning cells in a live process can leave an old imported source module in memory. After importing a newer notebook/source snapshot, use a fresh session or restart the kernel before execution, and preserve existing outputs first.

## Final evaluation and handoff

After validation-based selection, freeze the checkpoint, threshold, TTA, and filtering settings. Open the test partition once and retain results even if they are disappointing. Save case metrics and predictions. Send back progress.json and best_validation.json first; then transfer best.pt for local inference. Large checkpoints are not committed to Git.

This deadline release uses a single patient holdout. It does not establish multicenter external validity, clinical utility, or a completed five-fold paper reproduction.
