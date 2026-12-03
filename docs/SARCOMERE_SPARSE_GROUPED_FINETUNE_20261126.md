# Sparse Multiclass Fine-Tuning Follow-Up (2026-11-26)

## What ran

- Server: 5090 (`dianjing5090`, RTX 5090 D v2)
- Data source: `/home/duyanhong/Dataspace/jijie`; 200 `final_200` training IDs, 32 held-out test IDs
- Target rule: preserve explicit classes 10-13 (Z/T/M/side), map explicit other foreground classes to task background through the existing class remapper, and set original background/unlabeled pixels to ignore 255
- Initialization: frozen 180-epoch `jijie_sarcomere_v0_5_final200_5090_retrain/model_best.pth.tar`
- Train: existing `train.py`, `ce_dice`, partial-label ignore, focus-valid crop, 1024 crop, batch 1, LR 1e-4, 10 epochs per fold; each fold has 160 train / 40 validation samples, grouped by patient ID prefix
- Each fold saved to its own `run/jijie/sparse_z_groupcv_fold_XX_20261125/`; baseline is unchanged

## Independent test split result

The 32 test samples use disjoint patient groups from the 200 training samples. They were evaluated with sparse targets, so only explicitly labeled pixels count and unlabeled areas are ignored. This is more relevant than a naïve full-mask score, but it still does not estimate error in unannotated tissue.

| Class | Baseline IoU | 1-epoch multiclass smoke IoU | Baseline Dice | Smoke Dice | Baseline recall | Smoke recall |
|---|---:|---:|---:|---:|---:|---:|
| Z line | 0.4128 | 0.7313 | 0.5844 | 0.8448 | 0.4202 | 0.7863 |
| T tubule | 0.0000 | 0.0093 | 0.0000 | 0.0183 | 0.0000 | 0.0093 |
| M line | 0.2087 | 0.6322 | 0.3453 | 0.7747 | 0.2099 | 0.6612 |
| Side tubule | 0.1030 | 0.5525 | 0.1867 | 0.7118 | 0.1044 | 0.6553 |

Only 18.75% of test pixels were evaluable; 81.25% were ignored. On known labels, mean IoU across four target classes increased 0.1811→0.4813 and mean Dice 0.2791→0.5874. This is promising out-of-group evidence, but it is one short fine-tune checkpoint and partial-label scoring. T-tubule recall remains near zero.

## Grouped-fold stability check

The 200 train IDs were split by patient group into five folds (160/40 each). Each fold ran 10 epochs and selected a checkpoint using mean target IoU on its held-out fold. Paired validation scores:

| Fold | Baseline known-label mean IoU | Sparse fine-tune mean IoU | Baseline mean Dice | Sparse fine-tune mean Dice |
|---:|---:|---:|---:|---:|
| 0 | 0.330 | 0.600 | 0.430 | 0.660 |
| 1 | 0.400 | 0.670 | 0.540 | 0.790 |
| 2 | 0.300 | 0.590 | 0.400 | 0.660 |
| 3 | 0.320 | 0.600 | 0.420 | 0.670 |
| 4 | 0.300 | 0.590 | 0.400 | 0.660 |

Mean per-class validation IoU across the five held-out folds:

| Class | Baseline | Sparse fine-tune |
|---|---:|---:|
| Z line | 0.659 | 0.882 |
| T tubule | 0.075 | 0.074 |
| M line | 0.429 | 0.769 |
| Side tubule | 0.145 | 0.719 |

Important limitation: this is **not a strict five-fold cross-validation estimate**. The initialization checkpoint was originally trained on all 200 `final_200` IDs, so each fold's validation groups were already seen by the source checkpoint. These fold results measure short fine-tuning stability on known labels, not independent generalization. The separate 32-sample test split remains the only out-of-training-group evaluation here.

## Artifacts

- Fold manifests: `outputs/research/sparse_z_group_folds_20261125/`
- Fold checkpoints: `run/jijie/sparse_z_groupcv_fold_00_20261125/` through `_04_`
- Candidate fold metrics: `outputs/eval/sparse_z_groupcv_fold_00_20261125/` through `_04_`
- Paired baseline metrics: `outputs/eval/sparse_z_groupcv_fold_00_baseline_20261125/` through `_04_baseline_`
- Held-out test metrics and class CSVs are copied into local `outputs/research/` as `sparse_z_multiclass_20261125_*`
- Baseline SHA-256 remained `f3fa2481b3190abc02f49fd84f0690efdf98a8978eeea3b9cb6756e74a8b51f2`; multiclass smoke SHA-256 is `adfcaeb5068eb762afbc2f90fb5553cf032ce39483b5824da9041496d1ae05d1`

## Decision and next experiment

Do not replace the baseline yet. The explicit-label gains justify continuing, especially for Z/M/side detection; they do not establish completeness or anatomical-link correctness. Next, start each grouped fold from a checkpoint that has not seen that fold's labels (or train each fold from a common external pretrained initialization), then run enough epochs with patient-group validation. Preserve out-of-fold predictions for all 200 samples, separately review predicted-only regions with a pathologist, and handle T-tubule recall as a targeted failure. Only after this should the new detector be reconnected to local-period/phase-based adjacent-Z linking.
