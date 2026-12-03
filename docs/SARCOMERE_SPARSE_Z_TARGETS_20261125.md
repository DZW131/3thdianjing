# Sparse Z-Line Training Targets (2026-11-25)

## Purpose

Prepare an isolated binary supervision target for a future Z-line detector without converting unlabeled/background pixels into negative supervision. This is a data-preparation experiment only; it does not alter the production loader, model, training configuration, or checkpoints.

## Encoding

For each indexed mask in the `final_200/train.txt` manifest:

- `1`: pixels explicitly labeled as original class 10 (Z line).
- `0`: pixels explicitly labeled as another known foreground class (IDs 1-9 and 11-13).
- `255`: original background, explicit ignore pixels, and unknown IDs.

This conservative mapping uses only explicit non-Z annotations as negative evidence. It does not claim that physician labels exhaustively cover all Z lines. The generated target is still a region mask, not a centerline heatmap; converting broad or fragmented Z labels into a stable centerline target requires a separately validated method.

## Audit result

Input: `data/jijie/ImageSets/Segmentation/tasks/sarcomere/final_200/train.txt` and `data/jijie/SegmentationClass`.

- Listed samples: 200
- Target masks generated: 200
- Missing masks: 0
- Explicit Z positive pixels: 9,799,743
- Explicit non-Z negative pixels: 130,385,148
- Ignored pixels: 686,604,933
- Total pixels: 826,789,824

Local output: `outputs/research/sparse_z_targets_final200_20261125_v2/`, including per-sample counts, a summary JSON, and one target PNG per sample. The earlier `sparse_z_targets_final200_20261125` folder is a smaller 9-sample partial-labeled subset audit.

## Server data-version check

SSH access to the 5090 host was verified. Its 200 training IDs match the local manifest exactly, and its `/home/duyanhong/Dataspace/jijie` contains all 652 JPEG images and masks. The frozen sarcomere checkpoint `run/jijie/jijie_sarcomere_v0_5_newdata/model_best.pth.tar` is present (475,507,353 bytes), and the 5090 was idle during inspection.

However, SHA-256 comparison of the 200 same-ID masks found **197/200 differ** between local `data/jijie/SegmentationClass` and server `/home/duyanhong/Dataspace/jijie/SegmentationClass`. This is a real data-version discrepancy, not a manifest mismatch. The server-side target generation was therefore run separately and wrote to:

`/home/duyanhong/Workspace/3thdianjing_sarcomere_prior/outputs/research/sparse_z_targets_final200_20261125_server/`

Server-side counts: 9,807,354 Z pixels; 131,156,419 explicitly labeled non-Z foreground pixels; 685,826,051 ignored pixels; all 200 masks present. Use this server-side target set for any experiment initialized from the server checkpoint/data. The local `_v2` targets must not be mixed with it. The discrepancy's cause and which mask snapshot the checkpoint originally saw remain unverified; retain both snapshots and their provenance rather than overwriting either.

## Reproduce

```powershell
python tools/prepare_sparse_z_targets.py `
  --split-file data/jijie/ImageSets/Segmentation/tasks/sarcomere/final_200/train.txt `
  --mask-dir data/jijie/SegmentationClass `
  --output-dir outputs/research/sparse_z_targets_final200_20261125_v2 `
  --z-class-id 10
```

The output directory must not already exist. The local workspace lacks the raw JPEG image directory and a sarcomere checkpoint, so training cannot be reproduced locally. On the server, image/mask pairing and a baseline checkpoint exist, but model training/inference have not yet been run in this continuation. Do not treat this audit as a validation result or model improvement.

## Training follow-up

The server checkpoint's training log confirms it used `/home/duyanhong/Dataspace/jijie`. Sparse targets were used with the existing ignore-aware training/evaluation path, and a multiclass smoke plus grouped-fold short runs were completed; see [SARCOMERE_SPARSE_SMOKE_20261125.md](SARCOMERE_SPARSE_SMOKE_20261125.md) and [SARCOMERE_SPARSE_GROUPED_FINETUNE_20261126.md](SARCOMERE_SPARSE_GROUPED_FINETUNE_20261126.md).

The current fold runs are only fine-tuning stability analyses because their source checkpoint had already trained on all 200 fold samples. A strict out-of-fold experiment still needs an initialization that has not seen each fold's validation labels. Keep all candidates separate from the production baseline until that experiment and visual review are complete.
