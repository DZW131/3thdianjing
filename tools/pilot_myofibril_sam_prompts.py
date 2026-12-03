"""Bounded prompted-region transfer test, not a validated myofibril model.

Uses a separately verified micro-SAM checkpoint with the original SAM predictor.
Prompts come from the existing region pilot; these are NOT new human annotations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def file_digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def make_prompts(labels, image_shape, maximum=2):
    """Use farthest-point positive seeds and nearby predicted-mito negatives."""
    labels = np.asarray(labels)
    if labels.ndim != 2 or maximum < 1:
        raise ValueError('2D labels and positive maximum required')
    h, w = image_shape[:2]
    scale_rc = np.array([h/labels.shape[0], w/labels.shape[1]])
    components, _ = ndi.label(labels == 1, np.ones((3, 3)))
    sizes = np.bincount(components.ravel())
    owners = sorted(range(1, len(sizes)), key=lambda i: (-sizes[i], i))
    output = []
    for owner in owners:
        if sizes[owner] < 100 or len(output) >= maximum:
            continue
        mask = components == owner
        distances = ndi.distance_transform_edt(mask)
        inside = np.argwhere(distances >= min(2., distances.max()))
        first = np.unravel_index(int(np.argmax(distances)), mask.shape)
        points = [np.array(first)]
        for _ in range(2):
            d = np.min([np.linalg.norm(inside-point, axis=1) for point in points], axis=0)
            index = int(np.argmax(d))
            if d[index] < 4:
                break
            points.append(inside[index])
        rr, cc = np.nonzero(mask)
        lo = np.maximum([rr.min()-4, cc.min()-4], 0)
        hi = np.minimum([rr.max()+5, cc.max()+5], labels.shape)
        candidates = np.argwhere(labels == 2)
        if len(candidates):
            near = np.all((candidates >= lo) & (candidates < hi), axis=1)
            candidates = candidates[near]
        negatives = []
        if len(candidates):
            positives = np.asarray(points)
            distance = np.min(np.linalg.norm(candidates[:, None]-positives[None], axis=2), axis=1)
            for i in np.argsort(distance, kind='stable'):
                if distance[i] < 12:
                    continue
                q = candidates[i]
                if all(np.linalg.norm(q-other) >= 8 for other in negatives):
                    negatives.append(q)
                if len(negatives) == 6:
                    break
        rc = (np.asarray(points+negatives, float)+.5)*scale_rc
        xy = rc[:, ::-1]
        box = np.array([lo[1]*scale_rc[1], lo[0]*scale_rc[0],
                        min(w-1, hi[1]*scale_rc[1]), min(h-1, hi[0]*scale_rc[0])])
        output.append(dict(region_id=int(owner), seed_source='existing_predicted_region_NOT_human_GT',
            points_xy_native=xy.tolist(), point_labels=[1]*len(points)+[0]*len(negatives),
            box_xyxy_native=box.tolist(), input_region_grid_pixels=int(sizes[owner])))
    return output


def make_local_prompts(labels, image_shape, maximum=2, radius=48):
    """Do not ask SAM to treat a huge merged component as one anatomical object."""
    labels = np.asarray(labels)
    components, _ = ndi.label(labels == 1, np.ones((3, 3)))
    sizes = np.bincount(components.ravel())
    scale_rc = np.array(image_shape[:2])/np.array(labels.shape)
    rows = []
    for owner in sorted(range(1, len(sizes)), key=lambda i: (-sizes[i], i)):
        if len(rows) == maximum:
            break
        seed_mask = components == owner
        # Seed exclusion only; never remove these pixels from the original image.
        seed_mask[-max(1, round(.08*labels.shape[0])):] = False
        seed_mask[:2] = False
        seed_mask[:, :2] = False
        seed_mask[:, -2:] = False
        if seed_mask.sum() < 100:
            continue
        distance = ndi.distance_transform_edt(np.pad(seed_mask, 1))[1:-1, 1:-1]
        center = np.array(np.unravel_index(np.argmax(distance), labels.shape))
        lo = np.maximum(center-radius, 0)
        hi = np.minimum(center+radius+1, labels.shape)
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        local = np.where(components[sl] == owner, 1, np.where(labels[sl] == 2, 2, 0)).astype(np.uint8)
        local_shape = tuple(np.rint((hi-lo)*scale_rc).astype(int))
        prompts = make_prompts(local, local_shape, maximum=1)
        if not prompts:
            continue
        row = prompts[0]
        offset_xy = (lo*scale_rc)[::-1]
        row['points_xy_native'] = (np.array(row['points_xy_native'])+offset_xy).tolist()
        row['box_xyxy_native'] = (np.array(row['box_xyxy_native'])+np.tile(offset_xy, 2)).tolist()
        row.update(region_id=int(owner), seed_source='local_predicted_region_NOT_human_GT',
                   local_window_grid_rc=[lo.tolist(), hi.tolist()],
                   footer_seed_exclusion_fraction=.08, local_radius_grid_px=radius)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--regions', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-md5', required=True, help='Official publisher checksum, not a locally invented value')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=['dev04', 'dev05'])
    p.add_argument('--scale', type=float, default=.25)
    p.add_argument('--max-regions', type=int, default=2)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--prompt-mode', choices=['legacy', 'local'], default='local')
    args = p.parse_args()
    if args.output.exists() or args.threads < 1 or args.max_regions < 1:
        p.error('Fresh output and positive resource limits required')
    if file_digest(args.checkpoint, 'md5') != args.expected_md5.lower():
        p.error('Checkpoint does not match the published checksum')
    import torch
    from segment_anything import SamPredictor, sam_model_registry
    torch.set_num_threads(args.threads)
    model = sam_model_registry['vit_b'](checkpoint=None)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if 'model_state' in state:
        state = state['model_state']
    state = {k.removeprefix('sam.'): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().to(args.device)
    predictor = SamPredictor(model)
    args.output.mkdir(parents=True)
    records = []
    for case in args.cases:
        start = time.monotonic()
        image_path = args.inputs/case/'image.jpg'
        image = np.array(Image.open(image_path).convert('RGB'))
        label_path = args.regions/f'{case}_scale{args.scale}_labels.png'
        labels = np.array(Image.open(label_path))
        if labels.shape != (round(image.shape[0]*args.scale), round(image.shape[1]*args.scale)):
            raise ValueError('Image/label scale mismatch')
        prompts = (make_local_prompts(labels, image.shape, args.max_regions)
                   if args.prompt_mode == 'local' else make_prompts(labels, image.shape, args.max_regions))
        directory = args.output/case
        directory.mkdir()
        if prompts:
            with torch.inference_mode():
                predictor.set_image(image)
        for prompt in prompts:
            points = np.asarray(prompt['points_xy_native'], np.float32)
            point_labels = np.asarray(prompt['point_labels'])
            with torch.inference_mode():
                masks, scores, _ = predictor.predict(point_coords=points, point_labels=point_labels,
                    box=np.asarray(prompt['box_xyxy_native'], np.float32), multimask_output=True)
            results = []
            for i, (mask, score) in enumerate(zip(masks, scores)):
                name = f"region{prompt['region_id']}_candidate{i}"
                Image.fromarray(mask.astype(np.uint8)*255).save(directory/f'{name}.png')
                q = np.floor(points).astype(int)
                obeyed = mask[q[:, 1], q[:, 0]] == point_labels.astype(bool)
                canvas = image.copy()
                contour = mask & ~ndi.binary_erosion(mask)
                canvas[contour] = [255, 80, 180]
                panel = Image.fromarray(canvas)
                draw = ImageDraw.Draw(panel)
                for (x, y), label in zip(points, point_labels):
                    color = '#00FF00' if label else '#FF3030'
                    draw.ellipse((x-7, y-7, x+7, y+7), outline=color, width=3)
                panel.save(directory/f'{name}_overlay.png')
                results.append(dict(candidate=i, predicted_iou_score=float(score),
                    area_native_px=int(mask.sum()), prompt_adherence_fraction=float(obeyed.mean()),
                    anatomical_correctness='UNVERIFIED_REVIEW_REQUIRED'))
            prompt['candidates'] = results
            prompt['highest_model_score_candidate'] = int(np.argmax(scores))
            prompt['automatic_promotion_allowed'] = False
        (directory/'prompts_and_results.json').write_text(json.dumps(prompts, indent=2))
        records.append(dict(case=case, prompts=len(prompts), seconds=time.monotonic()-start,
            image_sha256=file_digest(image_path), label_sha256=file_digest(label_path)))
        print(json.dumps(records[-1]), flush=True)
    (args.output/'manifest.json').write_text(json.dumps(dict(cases=records,
        checkpoint_sha256=file_digest(args.checkpoint), checkpoint_md5=args.expected_md5,
        checkpoint_source='Official micro-SAM v2 EM organelles, Zenodo 11111294',
        backend='segment-anything==1.0 SamPredictor, NOT full micro-SAM package',
        torch_version=torch.__version__, device=args.device, threads=args.threads,
        prompt_mode=args.prompt_mode, script_sha256=file_digest(__file__),
        limitations=['EM checkpoint trained for mitochondria/nuclei, not myofibril specialist',
            'Prompts derived from previous model; no human correction introduced',
            'Model score and prompt adherence are not anatomical accuracy',
            'Do not replace source region masks without independent review']), indent=2))


if __name__ == '__main__':
    main()
