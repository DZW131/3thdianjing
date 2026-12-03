"""Compare public 3D Z-disc spacing proposals to scaled local 2D candidates.

This is a development-only distribution audit, not edge accuracy evaluation.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.jijie.scale_bar import compute_um_per_pixel


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(development_root, candidate_root, labels_csv, public_edges_csv, output_csv):
    development_root, candidate_root = Path(development_root), Path(candidate_root)
    labels_csv, public_edges_csv, output_csv = map(Path, (labels_csv, public_edges_csv, output_csv))
    if output_csv.exists():
        raise FileExistsError(f"choose a new output file: {output_csv}")
    labels = pd.read_csv(labels_csv)
    required = {"sample_id", "scale_bar_um", "visual_status"}
    if missing := required - set(labels.columns):
        raise ValueError(f"scale labels missing columns: {sorted(missing)}")
    if not labels.visual_status.eq("visually_confirmed").all():
        raise ValueError("all scale labels must be visually confirmed")

    public = pd.read_csv(public_edges_csv)
    public = public[public.support >= 0.75]
    public_median_um = float(public.axial_mean_um.median()) if len(public) else float("nan")
    rows = []
    for item in labels.itertuples(index=False):
        sample_id = str(item.sample_id)
        sample_dir = development_root / sample_id
        image_path = next((sample_dir / f"image{suffix}" for suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff")
                           if (sample_dir / f"image{suffix}").is_file()), None)
        if image_path is None:
            raise FileNotFoundError(f"no image found for {sample_id} under {sample_dir}")
        image = Image.open(image_path).convert("L")
        um_per_pixel, bar = compute_um_per_pixel(image, scale_bar_um=float(item.scale_bar_um))
        if bar is None or um_per_pixel is None:
            raise RuntimeError(f"scale-bar detection failed for {sample_id}")

        pairs_path = candidate_root / sample_id / "prediction" / "candidate_pairs.csv"
        if not pairs_path.is_file():
            raise FileNotFoundError(f"candidate-pair file missing: {pairs_path}")
        pairs = pd.read_csv(pairs_path)
        lengths_px = pd.to_numeric(pairs["length_px"], errors="coerce").dropna()
        lengths_um = lengths_px * um_per_pixel
        rows.append({
            "sample_id": sample_id,
            "scale_label_um": float(item.scale_bar_um),
            "scale_bar_width_px": int(bar["width"]),
            "um_per_pixel": float(um_per_pixel),
            "candidate_edge_count": int(len(lengths_um)),
            "local_candidate_median_um": float(lengths_um.median()) if len(lengths_um) else np.nan,
            "local_candidate_p10_um": float(lengths_um.quantile(0.10)) if len(lengths_um) else np.nan,
            "local_candidate_p90_um": float(lengths_um.quantile(0.90)) if len(lengths_um) else np.nan,
            "public_stable_edge_median_um": public_median_um,
            "local_to_public_median_ratio": (
                float(lengths_um.median() / public_median_um)
                if len(lengths_um) and np.isfinite(public_median_um) and public_median_um > 0 else np.nan),
            "image_sha256": sha256(image_path),
            "candidate_pairs_sha256": sha256(pairs_path),
        })
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--scale-labels", required=True, type=Path)
    parser.add_argument("--public-edges", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.development_root, args.candidate_root, args.scale_labels,
                 args.public_edges, args.output)
    print(result[["sample_id", "um_per_pixel", "candidate_edge_count",
                  "local_candidate_median_um", "public_stable_edge_median_um"]].to_string(index=False))


if __name__ == "__main__":
    main()
