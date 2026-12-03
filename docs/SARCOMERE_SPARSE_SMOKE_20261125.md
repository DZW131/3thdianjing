# Sparse Z-Line Fine-Tuning Smoke Experiment (2026-11-25)

## Scope and safety

This is a one-epoch smoke experiment, not a final model or a completed five-fold study. It started from the frozen 180-epoch baseline and saved separate checkpoints; the baseline checkpoint and production configs were not overwritten. Training used the 200 server-side `final_200` IDs, and evaluation used the separate 32-ID test split. The test groups are distinct from the training groups in the manifest.

The local and server copies of the same 200 mask filenames differ in 197 SHA-256 hashes. The run therefore used the server-side images, masks, and manifest together. The 5090 baseline training log identifies `/home/duyanhong/Dataspace/jijie` as its data source.

## Sparse supervision target

Training target generation preserved annotated source classes 1-13, while mapping original background 0 and unknown IDs to ignore 255. Under the existing sarcomere class remapping, explicit classes 1-9 become known background for the sarcomere task, while Z/T/M/side labels remain their distinct output classes. Thus:

- Z, T, M, side labels that doctors explicitly marked remain positive for their own class.
- Explicitly marked non-sarcomere foreground provides negative evidence for the sarcomere classes.
- Original background and unlabeled pixels are ignored, not treated as negative.

Server train target counts: 200/200 masks prepared; Z 9,807,354 px; all explicit non-Z foreground 131,156,419 px; ignore 685,826,051 px. Test targets: 32/32 masks prepared; Z 1,872,569 px; explicit non-Z foreground 23,281,330 px; ignore 109,063,829 px. About 18.75% of test pixels were evaluable; the rest were ignored.

## Initial one-epoch result

Comparison uses the same test images and sparse multiclass GT mask. Metrics are computed only on explicit labels. They are known-label agreement, not exhaustive segmentation precision/recall: predictions on unannotated pixels do not count as false positives.

| Structure | Baseline IoU | Smoke IoU | Baseline Dice | Smoke Dice | Baseline P / R | Smoke P / R |
|---|---:|---:|---:|---:|---:|---:|
| Z line | 0.4128 | 0.7313 | 0.5844 | 0.8448 | 0.9591 / 0.4202 | 0.9128 / 0.7863 |
| T tubule | 0.0000 | 0.0093 | 0.0000 | 0.0183 | 0.0000 / 0.0000 | 0.9336 / 0.0093 |
| M line | 0.2087 | 0.6322 | 0.3453 | 0.7747 | 0.9731 / 0.2099 | 0.9352 / 0.6612 |
| Side tubule | 0.1030 | 0.5525 | 0.1867 | 0.7118 | 0.8819 / 0.1044 | 0.7788 / 0.6553 |

The four-class mean IoU rose from 0.1811 to 0.4813; mean Dice from 0.2791 to 0.5874. Z-line recall and M/side-tubule known-label recall rose substantially. T-tubule recall remains effectively zero and requires its own diagnosis. One epoch and one test cohort are not sufficient to accept the candidate; the large changes must be confirmed across grouped folds and reviewed visually.

The run used the existing `ce_dice` training path with `--partial-label-supervision`, `--train-focus-valid-labels`, a 1024 random crop, batch size 1, and requested LR 1e-4. The scheduler decayed LR to 1e-6 by the end of the epoch. Train loss was 0.4851 over 200 steps, about 15 seconds. No validation split existed in the saved manifest, so this run used the explicit no-validation/final-checkpoint smoke mode.

## Separate Z-only probe (not a multiclass candidate)

A second one-epoch binary probe encoded every explicitly labeled non-Z sarcomere structure as background. On the same test set's known Z/non-Z pixels, Z IoU rose 0.4128→0.7011 and Dice 0.5844→0.8243. Because this representation suppresses T/M/side distinctions, its checkpoint is for Z-only diagnosis only and must not replace the multiclass baseline.

## Artifacts

Server checkpoints:

- Frozen baseline: `/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/run/jijie/jijie_sarcomere_v0_5_final200_5090_retrain/model_best.pth.tar`
- Multiclass smoke: `/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/run/jijie/sparse_multiclass_smoke_20261125/model_best.pth.tar`
- Z-only diagnostic smoke: `/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/run/jijie/sparse_z_smoke_20261125_v2/model_best.pth.tar`

Server metrics:

- `outputs/eval/sparse_z_multiclass_20261125_baseline/metrics_summary.json`
- `outputs/eval/sparse_z_multiclass_20261125_smoke/metrics_summary.json`
- Z-only comparison: `outputs/eval/sparse_z_smoke_20261125_baseline_known_region/metrics_summary.json` and `outputs/eval/sparse_z_smoke_20261125_v2_known_region/metrics_summary.json`

Same-sample visual exports (baseline first, smoke second):

![Baseline sparse-label overlay](/D:/work/fenge/outputs/research/sparse_z_multiclass_smoke_20261125_baseline.png)

![One-epoch sparse-supervision overlay](/D:/work/fenge/outputs/research/sparse_z_multiclass_smoke_20261125_candidate.png)

## Decision

Keep the baseline as the production/reference model. The smoke result is promising enough to justify a proper grouped five-fold experiment, but not deployment. Next, freeze/hash the server dataset snapshot, create patient-group folds, run sparse multiclass fine-tuning with per-fold baselines, report per-class metrics on known labels plus coverage, and manually inspect candidate-only predictions outside annotations. Separately tune T-tubule recall. No claim is made about full-image anatomical completeness until a physician-reviewed ROI is available.

Update: the grouped 5-fold short-run follow-up and its key limitation (the source checkpoint had already seen every fold) are documented in [SARCOMERE_SPARSE_GROUPED_FINETUNE_20261126.md](SARCOMERE_SPARSE_GROUPED_FINETUNE_20261126.md). Treat it as fine-tune stability analysis, not strict cross-validation.
