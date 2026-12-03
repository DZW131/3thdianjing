"""Profile local texture alignment along predicted Z boundaries; emit hypotheses only."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from sarcgraph_texture import texture_fields


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sample(field, point):
    return [float(map_coordinates(a, np.asarray(point).reshape(2, 1), order=1, mode="nearest")[0])
            for a in field]


def local_axes(fields, point, normal, offsets=(-8., -4., 4., 8.)):
    out = []
    for field in fields:
        weights, angles = [], []
        for d in offsets:
            q, tr, tc = sample(field, point + normal*d)
            if q > 0:
                weights.append(q)
                angles.append((tr*tr-tc*tc, 2*tr*tc))
        if not weights:
            out.append((0., np.array([0., 1.])))
            continue
        c2 = sum(w*v[0] for w, v in zip(weights, angles))
        s2 = sum(w*v[1] for w, v in zip(weights, angles))
        concentration = math.hypot(c2, s2)/max(sum(weights), 1e-9)
        theta = .5*math.atan2(s2, c2)
        out.append((float(np.mean(weights)*concentration),
                    np.array([math.cos(theta), math.sin(theta)])))
    return out


def boundary_samples(z, scale=.25, spacing=4.):
    a = np.array([float(z["p1_y"])*scale, float(z["p1_x"])*scale])
    b = np.array([float(z["p2_y"])*scale, float(z["p2_x"])*scale])
    delta = b-a
    length = float(np.linalg.norm(delta))
    if length < 1e-6:
        return []
    tangent = delta/length
    normal = np.array([-tangent[1], tangent[0]])
    count = max(2, math.ceil(length/spacing)+1)
    return [(float(s), a+tangent*s, normal) for s in np.linspace(0, length, count)]


def profile_case(case, image, z_rows, edges, scale=.25, spacing=4.):
    gray = np.asarray(image.convert("L").resize(
        (round(image.width*scale), round(image.height*scale)),
        Image.Resampling.BILINEAR), dtype=np.float32)
    fields = texture_fields(gray, scales=(2., 4., 8.))
    zmap = {int(r["particle"]): r for r in z_rows}
    neighbors = defaultdict(list)
    for e in edges:
        a, b = int(e["z1"]), int(e["z2"])
        neighbors[a].append((b, np.array([float(e["candidate2_row_grid"]),
                                          float(e["candidate2_col_grid"])])))
        neighbors[b].append((a, np.array([float(e["candidate1_row_grid"]),
                                          float(e["candidate1_col_grid"])])))
    rows = []
    for z_id, targets in sorted(neighbors.items()):
        for arc, point, normal in boundary_samples(zmap[z_id], scale, spacing):
            axes = local_axes(fields, point, normal)
            scores = []
            for neighbor, target in targets:
                v = target-point
                unit = v/max(float(np.linalg.norm(v)), 1e-9)
                per_scale = [q*abs(float(unit@t)) for q, t in axes]
                scores.append((neighbor, per_scale))
            means = [(n, float(np.mean(s))) for n, s in scores]
            best = max(means, key=lambda x: (x[1], -x[0]))
            second = max((s for n, s in means if n != best[0]), default=0.)
            winners = [max(scores, key=lambda x: (x[1][i], -x[0]))[0]
                       for i in range(len(fields))]
            rows.append({
                "case": case, "z_id": z_id, "arc_grid_px": arc,
                "neighbor_count": len(targets), "best_neighbor": best[0],
                "best_score": best[1], "runner_up_score": second,
                "margin": best[1]-second,
                "quality_mean": float(np.mean([q for q, _ in axes])),
                "best_neighbor_by_scale": ",".join(map(str, winners)),
                "scale_agreement": len(set(winners)) == 1,
            })
    return rows


def run(inputs, candidates_path, z_path, output, scale=.25, spacing=4.):
    inputs, output = Path(inputs), Path(output)
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    manifest = json.loads((inputs/"manifest.json").read_text(encoding="utf-8"))
    dev_cases = {s["development_id"]: s["sample_id"] for s in manifest["samples"]}
    cases = set(dev_cases.values())
    edges, zrows = read_csv(candidates_path), read_csv(z_path)
    by_case_e, by_case_z = defaultdict(list), defaultdict(list)
    for r in edges:
        if r["case"] in cases:
            by_case_e[r["case"]].append(r)
    for r in zrows:
        if r["case"] in cases:
            by_case_z[r["case"]].append(r)
    profiles, image_hashes = [], {}
    for dev, case in sorted(dev_cases.items()):
        path = inputs/dev/"image.jpg"
        with Image.open(path) as image:
            profiles.extend(profile_case(case, image, by_case_z[case], by_case_e[case],
                                         scale, spacing))
        image_hashes[case] = sha256(path)
    by_z = defaultdict(list)
    for r in profiles:
        by_z[(r["case"], r["z_id"])].append(r)
    per_z = []
    for (case, z_id), rows in sorted(by_z.items()):
        rows.sort(key=lambda r: float(r["arc_grid_px"]))
        runs, current = [], []
        for row in rows:
            eligible = (row["quality_mean"] >= .1 and row["best_score"] >= .1
                        and row["margin"] >= .05 and row["scale_agreement"])
            neighbor = int(row["best_neighbor"]) if eligible else None
            if neighbor is None or (current and current[-1][0] != neighbor):
                if current:
                    runs.append(current)
                current = []
            if neighbor is not None:
                current.append((neighbor, float(row["arc_grid_px"])))
        if current:
            runs.append(current)
        persistent = [run for run in runs if len(run) >= 3]
        per_z.append({
            "case": case, "z_id": z_id, "sampled_positions": len(rows),
            "eligible_positions": sum(r["quality_mean"] >= .1 and r["best_score"] >= .1
                                       and r["margin"] >= .05 and r["scale_agreement"] for r in rows),
            "persistent_runs_3plus": len(persistent),
            "persistent_distinct_neighbors": len({run[0][0] for run in persistent}),
        })
    raw_multi = sum(len({r["best_neighbor"] for r in rows
                         if r["quality_mean"] >= .1 and r["best_score"] >= .1
                         and r["margin"] >= .05 and r["scale_agreement"]}) > 1
                    for rows in by_z.values())
    persistent_multi = sum(r["persistent_distinct_neighbors"] > 1 for r in per_z)
    summary = {
        "cases": len(dev_cases), "sampled_boundary_positions": len(profiles),
        "z_profiles": len(by_z), "z_with_multiple_exploratory_neighbors": int(raw_multi),
        "z_with_two_neighbors_each_supported_at_3plus_consecutive_samples": int(persistent_multi),
        "minimum_persistent_run_samples": 3,
        "exploratory_quality_floor": .1, "score_floor": .1, "margin_floor": .05,
        "warning": "Texture-ranked neighbor slots are uncalibrated hypotheses, not bundle assignments or links."
    }
    output.mkdir(parents=True)
    with (output/"local_z_slot_profiles.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(profiles[0]))
        writer.writeheader(); writer.writerows(profiles)
    with (output/"per_z_slot_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_z[0]))
        writer.writeheader(); writer.writerows(per_z)
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    source = {"dev_manifest": inputs/"manifest.json",
              "candidate_pool": Path(candidates_path), "z_objects": Path(z_path)}
    (output/"input_manifest.json").write_text(json.dumps({
        "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in source.items()},
        "dev_image_sha256": image_hashes, "scale": scale, "sample_spacing_grid_px": spacing
    }, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--z-objects", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scale", type=float, default=.25)
    p.add_argument("--sample-spacing", type=float, default=4.)
    a = p.parse_args()
    print(json.dumps(run(a.inputs, a.candidates, a.z_objects, a.output,
                         a.scale, a.sample_spacing), indent=2), flush=True)


if __name__ == "__main__":
    main()
