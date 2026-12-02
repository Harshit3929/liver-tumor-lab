# V2: focused liver-ROI fine-tuning

V1 missed the quality objective: 48.44% mean positive-patient tumor Dice and 7.48 false-positive lesions per patient on its 21-patient internal test. The inference search did not improve small-lesion sensitivity on the same validation patients. Preserve those results. V2 is a new development experiment, not a relabeling of V1 or another threshold search.

## Hypothesis and concrete changes

V1 resized a broad body view to 320 pixels. V2 first locates the liver using the frozen V1 checkpoint and uses a 448-pixel liver-region input for refinement. This aims to lose less local detail while reducing unrelated anatomy. It is a plausible hypothesis, not an established performance improvement.

- Coarse model: the verified V1 epoch-44 weights, unchanged.
- Fine model: the same 2.5D attention decoder/ResNet34 architecture, initialized from V1 and fine-tuned with a fresh optimizer.
- Training crops: training-reference whole-liver bounds with 20 mm context; sampling includes spatial/scale augmentation. Using training labels for sampling is allowed; validation crops never use reference masks.
- Validation/inference crops: largest predicted 26-connected liver component, enclosed 3D holes filled, 20 mm bounding-box margin. A 5 mm physical safety gate limits tumor predictions to the predicted liver neighborhood. Empty organ localization uses a documented input-derived fallback.
- Higher-resolution ROI: 448 x 448 in-plane pixels; native z spacing and original-grid reconstruction retained. The cropped z range includes context for neighboring slices.
- Sampling: 40% small lesion instances, 25% any lesion instance, 25% healthy-liver examples, 10% background. Small-lesion size comes from native annotation geometry, before resizing. Negative cases remain eligible.
- Loss: the existing regional Dice + weighted CE + focal objective remains fixed, isolating the crop/sampling change from an additional loss redesign.
- Checkpoint score: 0.60 tumor Dice + 0.25 lesion F1 + 0.15 sub-10-mm sensitivity, declared before the V2 run. F1 penalizes false-positive detection. Every component and false-positive count is reported separately.

## Fixed data and evaluation roles

Use the original 90 training and 20 validation patients. Do not train on or score the 21 now-exposed V1 test patients in this notebook. Parent-manifest identity, source file hashes, and split membership are preserved.

Validation/inference uses predicted ROIs and complete original-grid reference masks. Tumors lost by the coarse crop/gate still count as misses; the code never reports ground-truth-cropped validation accuracy as end-to-end inference. Crop/gate coverage is saved as a diagnostic. Reference-based slice/zoom selection is used only to display failure examples, after predictions have been made.

V2's development gate requires a higher combined score and higher small-lesion sensitivity, with non-decreasing lesion F1, compared with the V1 threshold-0.5 development comparator. That comparator is explicitly different from V1's frozen threshold-0.35 test protocol. This does not change or replace the recorded V1 test result.

Passing a development gate does not establish independent performance. The original test set is exposed; a later claim needs a separate confirmatory cohort or an explicitly labeled exploratory comparison. No target score is promised in advance.

## Kaggle execution

Import `notebooks/kaggle_train_roi_v2.ipynb`. Attach either the original training output/ZIP or the completed evaluation output/ZIP. The input resolver accepts both `liver_run/best.pt` and `liver_evaluation_v1/model/best.pt` layouts and checks the same verified V1 checksum.

Enable an NVIDIA GPU and Internet. TPU is not supported. The notebook runs arithmetic/geometry/input tests, fetches only the 110 train/validation cases, creates ROI caches, saves V1 diagnostic overlays, and runs a real 448-pixel GPU forward/backward memory pilot before training.

Default budget: 40 epochs maximum, 250 steps per epoch, batch size 4, AdamW learning rate 8e-5, validation after the first epoch and every four epochs thereafter. Training is capped at 5.5 hours and reduced further if setup consumes the overall job budget. These are limits, not a measured duration or convergence guarantee. Use the actual GPU quota shown by Kaggle.

## Saved artifacts

```text
liver_roi_v2/
  parent_manifest.json
  frozen_roi_manifest.json
  stage1.pt
  latest.pt
  best.pt
  best_validation.json
  development_comparison.json
  gpu_pilot.json
  baseline_validation/diagnostics/
  validation_best/cases/
  validation_best/diagnostics/
  coarse_validation/
  inference_config.json
  inference_bundle.zip
```

Best-checkpoint case reports/images are preserved separately from the last epoch. A timed-out partial validation cannot select a checkpoint. The selected output remains a candidate if the development gate fails.

For inference, keep best.pt, stage1.pt, and inference_config.json together. V2 checkpoints carry their preprocessing type, so the V1 evaluator explicitly rejects them rather than using the wrong crop. The viewer/CLI dispatches V2 through its paired organ-and-refinement pipeline.

For resume, attach the **complete V2 output**, including latest.pt, stage1.pt, parent_manifest.json, frozen_roi_manifest.json, and coarse_validation/. A directory or ZIP is supported. Saved coarse predictions preserve validation crop identity when scratch CT caches need to be rebuilt. Keep the same source snapshot and training parameters; hash mismatches are errors, not fields to edit away.

## Measured outcome (2026-11-30)

The run completed 40 epochs in 1.57 training/validation hours and selected epoch 32. On the original validation cohort, tumor Dice increased from 69.52% to 75.04%, and sub-10-mm detections increased from 6/35 to 22/35. False-positive lesions increased from 3.45 to 7.80 per patient; lesion precision fell from 53.38% to 42.22%. The predeclared development gate passed. These results do not establish independent performance. Source/checkpoints/reports were audited; the original V1 test result remains unchanged.
