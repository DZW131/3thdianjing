"""Audit local spectral periods against geometry-derived weak Z-pair references.

Pairs are generated from partial physician Z masks by explicit geometric rules.
They are not anatomical adjacency ground truth and must not be used as a test set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def components(mask: np.ndarray, min_area: int):
    labels, count = ndi.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    result = []
    for component_id in range(1, count + 1):
        points = np.argwhere(labels == component_id)
        if len(points) < min_area:
            continue
        centered = points - points.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh(centered.T @ centered / max(1, len(points) - 1))
        major = int(np.argmax(eigenvalues))
        minor = 1 - major
        elongation = float(np.sqrt(max(eigenvalues[major], 0) / max(eigenvalues[minor], 1e-6)))
        if elongation < 2.0:
            continue
        tangent = eigenvectors[:, major].astype(float)
        normal = np.array([-tangent[1], tangent[0]])
        result.append({
            "id": component_id,
            "center_rc": points.mean(axis=0),
            "tangent_rc": tangent,
            "normal_rc": normal,
            "length_px": float(4 * np.sqrt(max(eigenvalues[major], 0))),
            "width_px": float(4 * np.sqrt(max(eigenvalues[minor], 0))),
            "area_px": int(len(points)),
            "elongation": elongation,
        })
    return result


def derive_mutual_pairs(objects, um_per_px: float, min_um=0.6, max_um=4.0,
                        angle_tolerance_deg=20.0):
    nearest = {}
    for i, a in enumerate(objects):
        options = []
        for j, b in enumerate(objects):
            if i == j:
                continue
            tangent_b = b["tangent_rc"]
            if float(np.dot(a["tangent_rc"], tangent_b)) < 0:
                tangent_b = -tangent_b
            if abs(float(np.dot(a["tangent_rc"], tangent_b))) < np.cos(np.deg2rad(angle_tolerance_deg)):
                continue
            tangent = a["tangent_rc"] + tangent_b
            tangent /= np.linalg.norm(tangent) + 1e-8
            normal = np.array([-tangent[1], tangent[0]])
            delta = b["center_rc"] - a["center_rc"]
            along_px = abs(float(delta @ tangent))
            across_um = abs(float(delta @ normal)) * um_per_px
            max_along = max(20.0, (a["length_px"] + b["length_px"]) / 2)
            if min_um <= across_um <= max_um and along_px <= max_along:
                options.append((across_um, along_px, j, tangent, normal))
        if options:
            nearest[i] = min(options, key=lambda x: (x[0], x[1]))

    pairs = []
    for i, selected in nearest.items():
        distance_um, along_px, j, tangent, normal = selected
        if j in nearest and nearest[j][2] == i and i < j:
            a, b = objects[i], objects[j]
            midpoint = (a["center_rc"] + b["center_rc"]) / 2
            pairs.append({
                "component_a": a["id"], "component_b": b["id"],
                "center_a_row": float(a["center_rc"][0]), "center_a_col": float(a["center_rc"][1]),
                "center_b_row": float(b["center_rc"][0]), "center_b_col": float(b["center_rc"][1]),
                "midpoint_row": float(midpoint[0]), "midpoint_col": float(midpoint[1]),
                "weak_pair_axis_angle_rad": float(np.arctan2(normal[0], normal[1]) % np.pi),
                "weak_gap_um": float(distance_um), "axial_offset_px": float(along_px),
                "orientation_cosine": float(abs(np.dot(a["tangent_rc"], b["tangent_rc"]))),
                "elongation_a": a["elongation"], "elongation_b": b["elongation"],
                "area_a_px": a["area_px"], "area_b_px": b["area_px"],
            })
    return pairs


def nearest_tile(row: float, col: float, tile_rows: list[dict]):
    if not tile_rows:
        return None
    return min(tile_rows, key=lambda r: (float(r["center_y"]) - row) ** 2
                                       + (float(r["center_x"]) - col) ** 2)


def build_overlay(image_path: Path, annotation: np.ndarray, pairs: list[dict], out: Path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    z = annotation == 10
    edge = z ^ ndi.binary_erosion(z)
    edge_y, edge_x = np.where(edge)
    for y, x in zip(edge_y.tolist(), edge_x.tolist()):
        image.putpixel((x, y), (0, 230, 220))
    for idx, p in enumerate(pairs, 1):
        a = (p["center_a_col"], p["center_a_row"])
        b = (p["center_b_col"], p["center_b_row"])
        draw.line([a, b], fill=(255, 210, 0), width=4)
        draw.ellipse([a[0] - 5, a[1] - 5, a[0] + 5, a[1] + 5], fill=(255, 60, 40))
        draw.ellipse([b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5], fill=(255, 60, 40))
        draw.text(((a[0] + b[0]) / 2 + 4, (a[1] + b[1]) / 2), str(idx), fill=(255, 255, 0))
    image.save(out, quality=92)


def run(inputs: Path, calibration_csv: Path, field_dir: Path, output: Path,
        min_area: int, min_um: float, max_um: float, angle_tol: float):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    manifest = json.loads((inputs / "manifest.json").read_text(encoding="utf-8"))
    calibration = {}
    with calibration_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            calibration[row.get("image_sha256", "")] = row
    all_pairs, summaries = [], []
    output.mkdir(parents=True)
    for sample in manifest["samples"]:
        dev = sample["development_id"]
        d = inputs / dev
        image_path = d / "image.jpg"
        image_sha = file_hash(image_path)
        if image_sha != sample["sha256"]["image"]:
            raise ValueError(f"input image hash mismatch: {dev}")
        cal = calibration.get(image_sha)
        if not cal or cal.get("status") != "auto_consensus" or not cal.get("um_per_pixel"):
            summaries.append({"development_id": dev, "scale_status": cal.get("status") if cal else "no_exact_match",
                              "weak_pairs": 0, "note": "skipped without accepted exact-hash scale"})
            continue
        scale = float(cal["um_per_pixel"])
        annotation = np.asarray(Image.open(d / "annotation.png"))
        candidates = components(annotation == 10, min_area)
        pairs = derive_mutual_pairs(candidates, scale, min_um, max_um, angle_tol)

        tiles_path = field_dir / dev / "tile_fields.csv"
        tiles = list(csv.DictReader(tiles_path.open(encoding="utf-8-sig"))) if tiles_path.exists() else []
        for pair in pairs:
            tile = nearest_tile(pair["midpoint_row"], pair["midpoint_col"], tiles)
            if tile:
                pair["local_spectral_period_um"] = float(tile["period_um"])
                pair["local_spectral_peak_fraction"] = float(tile["periodicity_score"])
                pair["local_spectral_boundary_peak"] = tile["frequency_band_boundary_peak"]
                pair["local_periodic_candidate_pass"] = tile["periodic_candidate"]
                pair["gap_to_spectral_ratio"] = pair["weak_gap_um"] / max(pair["local_spectral_period_um"], 1e-8)
                angle = float(tile["axis_angle_rad"])
                pair_angle = pair["weak_pair_axis_angle_rad"]
                pair["pair_axis_angle_rad"] = pair_angle
                pair["spectral_axis_difference_deg"] = float(np.rad2deg(abs((angle - pair_angle + np.pi/2) % np.pi - np.pi/2)))
            else:
                pair.update({"local_spectral_period_um": "", "local_spectral_peak_fraction": "",
                             "local_spectral_boundary_peak": "", "local_periodic_candidate_pass": "",
                             "gap_to_spectral_ratio": "", "pair_axis_angle_rad": pair["weak_pair_axis_angle_rad"],
                             "spectral_axis_difference_deg": ""})
            pair.update({"development_id": dev, "case_group": sample["case"],
                         "scale_um_per_px": scale,
                         "reference_provenance": "geometry-derived from partial Z annotations; weak only"})
        all_pairs.extend(pairs)
        case_out = output / dev
        case_out.mkdir()
        build_overlay(image_path, annotation, pairs, case_out / "weak_pairs_overlay.jpg")
        if pairs:
            with (case_out / "weak_pairs.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        summaries.append({
            "development_id": dev, "scale_status": cal["status"], "um_per_pixel": scale,
            "eligible_elongated_z_fragments": len(candidates), "mutual_geometry_weak_pairs": len(pairs),
            "median_weak_gap_um": float(np.median([p["weak_gap_um"] for p in pairs])) if pairs else None,
            "median_local_spectral_period_um": float(np.median([p["local_spectral_period_um"] for p in pairs
                                                                  if p["local_spectral_period_um"] != ""])) if any(p["local_spectral_period_um"] != "" for p in pairs) else None,
            "weak_pair_scope": "derived, incomplete, not adjacency ground truth",
        })

    if all_pairs:
        with (output / "weak_z_pairs_all.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_pairs[0]))
            writer.writeheader()
            writer.writerows(all_pairs)
    with (output / "case_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(key for row in summaries for key in row))
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    (output / "run_manifest.json").write_text(json.dumps({
        "inputs_manifest_sha256": file_hash(inputs / "manifest.json"),
        "calibration_sha256": file_hash(calibration_csv),
        "field_audit": str(field_dir), "min_component_area_px": min_area,
        "spacing_um": [min_um, max_um], "orientation_tolerance_deg": angle_tol,
        "pair_generation": "mutual nearest among elongated annotated Z components with parallel axes, bounded off-axis displacement and limited along-axis offset",
        "limitations": [
            "The source physician Z labels are partial and non-exhaustive.",
            "Pair rules are derived from the same Z annotations; this is weak, potentially circular evidence, not independent adjacency truth.",
            "Pairs can be nonadjacent or belong to different myofibrils; no relation model was trained.",
            "Local spectral peak is a dominant texture period and may be unrelated to Z-Z spacing.",
            "Outputs must not be used to report anatomical precision, recall or sarcomere length.",
        ], "cases": summaries,
    }, indent=2), encoding="utf-8")
    return summaries, len(all_pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("outputs/research/sarcgraph_development_inputs"))
    p.add_argument("--calibration", type=Path, default=Path("outputs/mito_doctor_quant_20261029/scale_first_pass/calibration.csv"))
    p.add_argument("--fields", type=Path, default=Path("outputs/research/sarcomere_physical_fields_20261125_v4"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-area", type=int, default=20)
    p.add_argument("--min-spacing-um", type=float, default=0.6)
    p.add_argument("--max-spacing-um", type=float, default=4.0)
    p.add_argument("--angle-tolerance-deg", type=float, default=20.0)
    args = p.parse_args()
    cases, n = run(args.inputs, args.calibration, args.fields, args.output,
                   args.min_area, args.min_spacing_um, args.max_spacing_um,
                   args.angle_tolerance_deg)
    print(f"cases={len(cases)} weak_pairs={n} output={args.output}")


if __name__ == "__main__":
    main()
