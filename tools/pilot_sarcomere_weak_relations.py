"""Case-grouped frozen-encoder pilot on visually accepted, uncorrected proposals.

This is weak-label agreement, NOT anatomical reconstruction validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from sarcomere_relation_targets import affinity_targets
from sarcomere_relation_losses import pair_subtypes, pu_risk, subtype_affinity_loss


IGNORE = 65535
OFFSETS = [(0, 1), (1, 0), (0, 4), (4, 0)]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def targets(annotation, regions, grid=96, z_all_known=False):
    """Candidate identities are weak. Only known mito supplies non-myofibril negatives."""
    h, w = annotation.shape
    if h != w or h % grid or regions.shape != annotation.shape:
        raise ValueError('Matching square inputs divisible by grid required')
    step = h//grid
    mito = np.isin(annotation, [1, 2, 3, 4])
    native = regions.astype(np.uint16).copy()
    native[native == 0] = IGNORE
    conflict = mito & (regions > 0)
    native[mito] = 0
    native[conflict] = IGNORE
    ids = np.array(Image.fromarray(native).resize((grid, grid), Image.Resampling.NEAREST))
    def pool(a):
        return a.reshape(grid, step, grid, step).max(axis=(1, 3))
    znegative = (annotation > 0) & (annotation < 14) & (annotation != 10) if z_all_known else mito
    zpos, zneg = pool(annotation == 10), pool(znegative)
    zvalid = zpos ^ zneg
    affinity, valid = affinity_targets(ids, OFFSETS)
    values = np.concatenate([(ids > 0)[None], zpos[None], affinity]).astype(np.float32)
    known = np.concatenate([(ids != IGNORE)[None], zvalid[None], valid])
    values[~known] = 0
    return values, known, ids


class Head(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(256, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(),
                         nn.Conv2d(64, 6, 1))

    def forward(self, x):
        return F.interpolate(super().forward(x), (96, 96), mode='bilinear', align_corners=False)


def masked_loss(logits, truth, valid):
    loss = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
    terms = []
    for channel in range(6):
        mask = valid[:, channel]
        if not mask.any():
            continue
        target = truth[:, channel][mask]
        values = loss[:, channel][mask]
        present = []
        for category in [0, 1]:
            if (target == category).any():
                present.append(values[target == category].mean())
        terms.append(torch.stack(present).mean() * (1. if channel < 2 else .1))
    return torch.stack(terms).sum() if terms else logits.sum()*0


def metrics(probability, truth, valid):
    result = {}
    for label, channels in [('region', [0]), ('z', [1]), ('affinity', [2, 3, 4, 5])]:
        a = probability[:, channels] >= .5
        b = truth[:, channels] > .5
        m = valid[:, channels]
        tp, fp, fn = int((a & b & m).sum()), int((a & ~b & m).sum()), int((~a & b & m).sum())
        result[label] = dict(tp=tp, fp=fp, fn=fn, known=int(m.sum()),
            dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            iou=tp/(tp+fp+fn) if tp+fp+fn else None,
            precision=tp/(tp+fp) if tp+fp else None,
            recall=tp/(tp+fn) if tp+fn else None)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--acknowledge-weak-labels', action='store_true')
    p.add_argument('--z-negative-policy', choices=['mito', 'annotated'], default='mito')
    p.add_argument('--loss-policy', choices=['balanced', 'pu', 'group', 'pu-group'], default='balanced')
    p.add_argument('--z-prior-multiplier', type=float, default=1.)
    p.add_argument('--arms', nargs='+', choices=['random_frozen_encoder', 'em_frozen_encoder'],
                   default=['random_frozen_encoder','em_frozen_encoder'])
    args = p.parse_args()
    if args.output.exists() or args.epochs < 1 or not args.acknowledge_weak_labels or args.z_prior_multiplier <= 0:
        p.error('Fresh output, positive epochs and --acknowledge-weak-labels required')
    expected = 'b5000dc63885c7e1264f3c606e684fe18b32c2a32779f548571649159835b0ec'
    if digest(args.checkpoint) != expected:
        raise ValueError('EM checkpoint SHA256 does not match verified official checkpoint')
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.35)
    args.output.mkdir(parents=True)
    for source in [Path(__file__), Path(__file__).with_name('sarcomere_relation_targets.py'),
                   Path(__file__).with_name('sarcomere_relation_losses.py')]:
        shutil.copyfile(source,args.output/('source_used.py' if source == Path(__file__) else source.name))
    manifest = json.loads((args.data/'manifest.json').read_text())
    rows = sorted(manifest['rois'], key=lambda x: x['roi_id'])
    groups = sorted(set(r['case_group'] for r in rows))
    if len(groups) < 4:
        raise ValueError('At least four case groups required')
    validation_groups = groups[-2:]
    train_idx = [i for i, r in enumerate(rows) if r['case_group'] not in validation_groups]
    val_idx = [i for i, r in enumerate(rows) if r['case_group'] in validation_groups]
    frozen_hashes = {}
    target_list, valid_list, images, id_list, z_fractions = [], [], [], [], []
    for row in rows:
        directory = args.data/row['roi_id']
        for name, expected_hash in row['files_sha256'].items():
            if digest(directory/name) != expected_hash:
                raise ValueError('ROI source hash mismatch')
            frozen_hashes[str((directory/name).resolve())] = expected_hash
        image = Image.open(directory/'raw.png').convert('RGB')
        images.append(image)
        truth, valid, ids = targets(np.array(Image.open(directory/'physician_partial_semantic.png')),
                                 np.array(Image.open(directory/'model_bundle_CANDIDATE.tif')),
                                 z_all_known=args.z_negative_policy == 'annotated')
        target_list.append(truth)
        valid_list.append(valid)
        id_list.append(ids)
        z_candidate = np.array(Image.open(directory/'model_semantic_CANDIDATE.png')) == 10
        z_fractions.append(float(z_candidate.reshape(96,8,96,8).max((1,3)).mean()))
    truth = torch.tensor(np.stack(target_list), device=args.device)
    valid = torch.tensor(np.stack(valid_list), device=args.device)
    groups_for_loss = pair_subtypes(torch.tensor(np.stack(id_list).astype(np.int64),device=args.device),OFFSETS)
    z_prior = float(np.clip(np.mean(np.array(z_fractions)[train_idx])*args.z_prior_multiplier, .005, .4))
    from segment_anything import sam_model_registry
    results, predictions = {}, {}
    started = time.time()
    for arm in args.arms:
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)
        model = sam_model_registry['vit_b'](checkpoint=None)
        if arm == 'em_frozen_encoder':
            state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
            state = state.get('model_state', state)
            state = {key.removeprefix('sam.'): value for key, value in state.items()}
            model.load_state_dict(state, strict=True)
        model.to(args.device).eval()
        model.requires_grad_(False)
        embeddings = []
        with torch.no_grad():
            for i, image in enumerate(images):
                rgb = np.array(image.resize((1024, 1024), Image.Resampling.BILINEAR)).copy()
                x = torch.tensor(rgb, device=args.device).permute(2, 0, 1).float()[None]
                embeddings.append(model.image_encoder(model.preprocess(x)).cpu())
                print(json.dumps(dict(arm=arm, encoded=i+1, total=len(images))), flush=True)
        features = torch.cat(embeddings).to(args.device)
        del model, embeddings
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        # Matched small decoder initialization, training budget and deterministic order.
        torch.manual_seed(100)
        head = Head().to(args.device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        history = []
        for epoch in range(args.epochs):
            head.train()
            values = []
            indices = np.random.default_rng(42+epoch).permutation(train_idx).tolist()
            for start in range(0, len(indices), 2):
                ix = indices[start:start+2]
                optimizer.zero_grad()
                logits = head(features[ix])
                base_valid = valid[ix].clone()
                if 'group' in args.loss_policy:
                    base_valid[:,2:] = False
                loss = masked_loss(logits, truth[ix], base_valid)
                if 'group' in args.loss_policy:
                    loss = loss+subtype_affinity_loss(logits[:,2:],truth[ix,2:],valid[ix,2:],groups_for_loss[ix])
                if 'pu' in args.loss_policy:
                    loss = loss+pu_risk(logits[:,1],valid[ix,1]&(truth[ix,1] > .5),z_prior)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite loss')
                loss.backward()
                optimizer.step()
                values.append(float(loss.detach()))
            history.append(dict(epoch=epoch+1, loss=float(np.mean(values))))
            if (epoch+1) % 10 == 0:
                print(json.dumps(dict(arm=arm, **history[-1])), flush=True)
        head.eval()
        with torch.no_grad():
            probability = head(features).sigmoid().cpu().numpy()
        predictions[arm] = probability
        t, v = truth.cpu().numpy(), valid.cpu().numpy()
        results[arm] = dict(train=metrics(probability[train_idx], t[train_idx], v[train_idx]),
            diagnostic_holdout=metrics(probability[val_idx], t[val_idx], v[val_idx]),
            per_case={g: metrics(probability[[i for i,r in enumerate(rows) if r['case_group']==g]],
                                 t[[i for i,r in enumerate(rows) if r['case_group']==g]],
                                 v[[i for i,r in enumerate(rows) if r['case_group']==g]]) for g in groups}, history=history)
        results[arm]['predicted_z_fraction_by_roi'] = {row['roi_id']:float((probability[i,1] >= .5).mean()) for i,row in enumerate(rows)}
        np.savez_compressed(args.output/f'{arm}_probabilities.npz', probabilities=probability,
                            roi_ids=np.array([r['roi_id'] for r in rows]))
        torch.save(dict(head=head.state_dict(), arm=arm, epochs=args.epochs,
            source='visually accepted uncorrected weak proposals; NOT expert-corrected GT',
            encoder_checkpoint_sha256=expected if arm == 'em_frozen_encoder' else None,
            encoder_seed=42, head_seed=100, offsets_grid_rc=OFFSETS, grid_size=96,
            loss_policy=args.loss_policy, estimated_z_prior=z_prior,
            train_case_groups=[g for g in groups if g not in validation_groups],
            validation_case_groups=validation_groups), args.output/f'{arm}_head.pt')
        del features, head, optimizer
    for i, row in enumerate(rows):
        image = images[i]
        sheet = Image.new('RGB', (image.width*(1+len(args.arms)), image.height+48), 'white')
        for column, arm in enumerate(['raw']+args.arms):
            rgb = np.array(image).copy()
            if arm != 'raw':
                maps = predictions[arm][i]
                region = np.array(Image.fromarray(maps[0]).resize(image.size, Image.Resampling.BILINEAR)) >= .5
                z = np.array(Image.fromarray(maps[1]).resize(image.size, Image.Resampling.BILINEAR)) >= .5
                rgb[region] = (.75*rgb[region]+.25*np.array([245,195,30])).astype(np.uint8)
                rgb[z] = [0,220,230]
            sheet.paste(Image.fromarray(rgb), (column*image.width,48))
            ImageDraw.Draw(sheet).text((column*image.width+8,10), f"{row['roi_id']} {arm}", fill='black')
        sheet.save(args.output/f"{row['roi_id']}_comparison.jpg", quality=92)
    if any(digest(Path(path)) != expected_hash for path, expected_hash in frozen_hashes.items()):
        raise ValueError('Source modified during pilot')
    result = dict(results=results, elapsed_seconds=time.time()-started,
        train_rois=len(train_idx), diagnostic_holdout_rois=len(val_idx),
        validation_case_groups=validation_groups, epochs=args.epochs, device=args.device,
        z_negative_policy=args.z_negative_policy,
        loss_policy=args.loss_policy, estimated_z_prior=z_prior, z_prior_multiplier=args.z_prior_multiplier,
        prior_estimation='Mean max-pooled old predicted Z fraction over TRAIN ROIs only; uncertain weak prior',
        torch_version=torch.__version__, checkpoint_sha256=expected,
        script_sha256=digest(__file__), target_helper_sha256=digest(Path(__file__).with_name('sarcomere_relation_targets.py')),
        loss_helper_sha256=digest(Path(__file__).with_name('sarcomere_relation_losses.py')),
        source_manifest_sha256=digest(args.data/'manifest.json'), input_hashes=frozen_hashes,
        label_status='User viewed uncorrected proposals; weak supervision, not independently verified anatomy',
        limitations=['All cases previously used for development, not independent clinical validation',
            'Instance affinity derives from old region IDs, can preserve old merge/split errors',
            'Semantic negatives only physician-marked mitochondria, not exhaustive background',
            'Foreground Z from partial doctor annotations; unknown not individually labeled negative; optional PU uses marginal risk',
            'PU positive-selection assumptions are not verified for physician labels; prior is uncertain',
            'No manually confirmed adjacency relations, no sequence learning or alpha measurement',
            'Frozen EM organelles SAM features, NOT EM-DINO or a myofibril specialist',
            'Fixed final epoch and 0.5 threshold; these development images can inform policy, NOT an independent test'])
    (args.output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(complete=True, elapsed_seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
