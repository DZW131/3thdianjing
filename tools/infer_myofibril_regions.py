"""Apply the local region pilot checkpoint consistently to development images."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pilot_myofibril_region_learning import RegionUNet, normalize, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=[f'dev{i:02d}' for i in range(8)])
    p.add_argument('--scale', type=float, default=.25)
    a = p.parse_args()
    if a.output.exists() or not 0 < a.scale <= 1:
        p.error('Use new output directory and scale in (0,1]')
    torch.set_num_threads(4)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model = RegionUNet(); model.load_state_dict(checkpoint['model']); model.eval()
    a.output.mkdir(parents=True)
    rows = []
    for case in a.cases:
        path = a.inputs/case/'image.jpg'
        with Image.open(path) as source:
            im = source.convert('L')
            size = (int(im.width*a.scale), int(im.height*a.scale))
            if min(size) < 1:
                p.error('Scaled image too small')
            image = normalize(np.array(im.resize(size, Image.Resampling.BILINEAR)))
        probabilities = predict(model, image)
        np.save(a.output/f'{case}_scale{a.scale}_probabilities.npy', probabilities)
        labels = probabilities.argmax(0).astype(np.uint8)
        Image.fromarray(labels).save(a.output/f'{case}_scale{a.scale}_labels.png')
        rows.append(dict(case=case, shape=list(labels.shape), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(case, labels.shape, flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(cases=rows, scale=a.scale,
        normalization='per-image 1/99 percentiles after bilinear downsample; same as previous private TEM pilot',
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        status='development predictions; no myofibril GT'), indent=2))


if __name__ == '__main__':
    main()
