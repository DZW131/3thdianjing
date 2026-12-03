"""Audit the small public CellSMB SBF-SEM image/semantic-mask sample."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def _read_stack(path):
    image = Image.open(path)
    return np.stack([np.asarray(image.seek(i) or image) for i in range(image.n_frames)])


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(root):
    root = Path(root)
    raw_path = root / "raw-sbfsem-binned-substack.tif"
    mask_paths = {
        "myofibril": root / "cell1-segments" / "cell1-myofibrils-substack.tif",
        "mitochondria": root / "cell1-segments" / "cell1-mitochondria-substack.tif",
        "nucleus": root / "cell1-segments" / "cell1-nucleus-substack.tif",
    }
    raw = _read_stack(raw_path)
    result = {
        "dataset": "CellSMB sbfsem-cardiac-cell-segmenter-v1 public sample",
        "repository": "https://github.com/CellSMB/sbfsem-cardiac-cell-segmenter-v1",
        "raw_image": {"path": str(raw_path), "sha256": _sha256(raw_path),
                      "shape": list(raw.shape), "dtype": str(raw.dtype)},
        "masks": {},
        "interpretation": "algorithmic semantic masks; not expert ground truth or instance identities",
    }
    for label, path in mask_paths.items():
        mask = _read_stack(path)
        foreground = mask > 0
        if mask.shape[0] != raw.shape[0] or mask.shape[1] != raw.shape[1] * 2 or mask.shape[2] != raw.shape[2] * 2:
            raise ValueError(f"unexpected raw/mask scale relationship: {raw.shape} vs {mask.shape}")
        slice_counts = []
        for layer in foreground:
            _, count = ndimage.label(layer)
            slice_counts.append(int(count))
        volume_labels, component_count = ndimage.label(
            foreground, structure=ndimage.generate_binary_structure(3, 1))
        component_sizes = np.bincount(volume_labels.ravel())[1:]
        result["masks"][label] = {
            "path": str(path), "sha256": _sha256(path),
            "shape": list(mask.shape), "dtype": str(mask.dtype),
            "unique_values": np.unique(mask).astype(int).tolist(),
            "foreground_fraction": float(foreground.mean()),
            "per_slice_2d_component_count_4_connected": slice_counts,
            "volume_3d_component_count_6_connected": int(component_count),
            "largest_3d_component_fraction_of_foreground_6_connected": (
                float(component_sizes.max() / foreground.sum()) if len(component_sizes) else 0.0),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="extracted sample directory containing the raw TIFF and cell1-segments")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output JSON path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit(args.root), indent=2), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
