"""Audit two-ended local texture support for a frozen set of Z-slot hypotheses."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def eligible(row, quality_floor=.1, score_floor=.1, margin_floor=.05):
    return (str(row["scale_agreement"]).lower() == "true"
            and float(row["quality_mean"]) >= quality_floor
            and float(row["best_score"]) >= score_floor
            and float(row["margin"]) >= margin_floor)


def persistent_runs(rows, min_run=3):
    ordered = sorted(rows, key=lambda row: float(row["arc_grid_px"]))
    runs, current, current_neighbor = [], [], None
    for row in ordered:
        neighbor = int(row["best_neighbor"]) if eligible(row) else None
        if neighbor is None or (current and neighbor != current_neighbor):
            if len(current) >= min_run:
                runs.append(current)
            current = []
            current_neighbor = None
        if neighbor is not None:
            current.append(row)
            current_neighbor = neighbor
    if len(current) >= min_run:
        runs.append(current)
    return runs


def slot_point(z, run, scale=.25):
    arc = sorted(float(row["arc_grid_px"]) for row in run)[len(run) // 2]
    x1, y1 = float(z["p1_x"])*scale, float(z["p1_y"])*scale
    dx = (float(z["p2_x"])-float(z["p1_x"])) * scale
    dy = (float(z["p2_y"])-float(z["p1_y"])) * scale
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        raise ValueError("Degenerate Z segment")
    return (x1 + dx/length*arc, y1 + dy/length*arc), arc


def transverse_score(a, b, z):
    vx, vy = b[0]-a[0], b[1]-a[1]
    length = math.hypot(vx, vy)
    if length <= 1e-9:
        return 1.0
    tx = float(z["p2_x"])-float(z["p1_x"])
    ty = float(z["p2_y"])-float(z["p1_y"])
    tlen = math.hypot(tx, ty)
    if tlen <= 1e-9:
        return 1.0
    return abs((vx*tx + vy*ty)/(length*tlen))


def canonical_slot_key(row):
    parent, target = int(row["parent_z"]), int(row["target_z"])
    arcs = (float(row["source_slot_arc_grid_px"]),
            float(row["target_slot_arc_grid_px"]))
    if parent > target:
        parent, target = target, parent
        arcs = arcs[::-1]
    return (row["case"], parent, target, round(arcs[0], 3), round(arcs[1], 3))


def render_pair(image_path, z1, z2, source_point, target_point, output, scale=.25,
                transverse1=None, transverse2=None):
    with Image.open(image_path) as image:
        image = image.convert("L")
    points = [(float(z1[k]), float(z1[v])) for k, v in (("p1_x", "p1_y"), ("p2_x", "p2_y"))]
    points += [(float(z2[k]), float(z2[v])) for k, v in (("p1_x", "p1_y"), ("p2_x", "p2_y"))]
    points += [(source_point[0]/scale, source_point[1]/scale),
               (target_point[0]/scale, target_point[1]/scale)]
    margin = 150
    x0 = max(0, int(min(p[0] for p in points)-margin))
    y0 = max(0, int(min(p[1] for p in points)-margin))
    x1 = min(image.width, int(max(p[0] for p in points)+margin+1))
    y1 = min(image.height, int(max(p[1] for p in points)+margin+1))
    canvas = image.crop((x0, y0, x1, y1)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for z, color, tag in ((z1, (0, 235, 240), "parent Z"), (z2, (255, 165, 35), "target Z")):
        a = (float(z["p1_x"])-x0, float(z["p1_y"])-y0)
        b = (float(z["p2_x"])-x0, float(z["p2_y"])-y0)
        draw.line((*a, *b), fill=color, width=4)
        draw.text((a[0], a[1]), tag, fill=color, font=font)
    a = (source_point[0]/scale-x0, source_point[1]/scale-y0)
    b = (target_point[0]/scale-x0, target_point[1]/scale-y0)
    draw.line((*a, *b), fill=(255, 45, 180), width=3)
    for point, color in ((a, (0, 235, 240)), (b, (255, 165, 35))):
        draw.ellipse((point[0]-7, point[1]-7, point[0]+7, point[1]+7), fill=color, outline="white")
    header = Image.new("RGB", (canvas.width, 42), (24, 24, 24))
    hdraw = ImageDraw.Draw(header)
    hdraw.text((5, 5),
               f"Unverified reciprocal slot pair | transverse cos: {transverse1:.2f}, {transverse2:.2f}",
               fill="white", font=font)
    result = Image.new("RGB", (canvas.width, canvas.height+header.height), "black")
    result.paste(header, (0, 0)); result.paste(canvas, (0, header.height))
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output, quality=94)


def run(profiles_path, review_path, z_path, inputs_dir, output, scale=.25,
        transverse_max=.65):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    output.mkdir(parents=True)
    profiles = read_csv(profiles_path)
    review = read_csv(review_path)
    zrows = read_csv(z_path)
    zmap = defaultdict(dict)
    for row in zrows:
        zmap[row["case"]][int(row["particle"])] = row
    grouped = defaultdict(list)
    for row in profiles:
        grouped[(row["case"], int(row["z_id"]))].append(row)
    runs_by_z = {key: persistent_runs(rows) for key, rows in grouped.items()}
    dev_manifest_path = Path(inputs_dir)/"manifest.json"
    dev_manifest = json.loads(dev_manifest_path.read_text(encoding="utf-8"))
    dev_by_case = {item["sample_id"]: item["development_id"] for item in dev_manifest["samples"]}
    case_image = {item["sample_id"]: Path(inputs_dir)/item["development_id"]/"image.jpg"
                  for item in dev_manifest["samples"]}
    relation_rows, slot_rows = [], []
    rendered_pairs = set()
    image_dir = output/"reciprocal_pair_visuals"
    for item in review:
        case, parent = item["case"], int(item["parent_z"])
        neighbors = [int(v) for v in item["neighbors"].split(",") if v]
        for target in neighbors:
            source_runs = [r for r in runs_by_z.get((case, parent), [])
                           if int(r[0]["best_neighbor"]) == target]
            reciprocal_runs = [r for r in runs_by_z.get((case, target), [])
                               if int(r[0]["best_neighbor"]) == parent]
            base = {"case": case, "development_id": dev_by_case.get(case, "unknown"),
                    "parent_z": parent, "target_z": target,
                    "source_persistent_runs": len(source_runs),
                    "target_reciprocal_persistent_runs": len(reciprocal_runs),
                    "reciprocal_support": bool(source_runs and reciprocal_runs)}
            if not source_runs or not reciprocal_runs:
                relation_rows.append({**base, "slot_pair_combinations": 0,
                                      "pairs_transverse_at_both_ends": 0,
                                      "status": "no_two_ended_persistent_support"})
                continue
            z1, z2 = zmap[case][parent], zmap[case][target]
            pair_count = both_transverse = 0
            pair_records = []
            for run1 in source_runs:
                p1, arc1 = slot_point(z1, run1, scale)
                for run2 in reciprocal_runs:
                    p2, arc2 = slot_point(z2, run2, scale)
                    t1, t2 = transverse_score(p1, p2, z1), transverse_score(p1, p2, z2)
                    pass_geom = t1 <= transverse_max and t2 <= transverse_max
                    pair_count += 1
                    both_transverse += int(pass_geom)
                    rec = {**base, "source_slot_arc_grid_px": arc1,
                           "target_slot_arc_grid_px": arc2,
                           "source_slot_x_grid": p1[0], "source_slot_y_grid": p1[1],
                           "target_slot_x_grid": p2[0], "target_slot_y_grid": p2[1],
                           "slot_to_slot_distance_grid_px": math.dist(p1, p2),
                           "parent_transverse_cosine": t1,
                           "target_transverse_cosine": t2,
                           "transverse_at_both_ends": pass_geom,
                           "status": "unverified_reciprocal_candidate"}
                    slot_rows.append(rec)
                    pair_records.append((rec, p1, p2))
            relation_rows.append({**base, "slot_pair_combinations": pair_count,
                                  "pairs_transverse_at_both_ends": both_transverse,
                                  "status": "unverified_reciprocal_candidate"})
            undirected_pair = (case, min(parent, target), max(parent, target))
            if undirected_pair in rendered_pairs:
                continue
            rendered_pairs.add(undirected_pair)
            image_path = case_image[case]
            for idx, (rec, p1, p2) in enumerate(pair_records):
                # Render every reciprocal combination, including failed geometry, for auditability.
                name = f"{dev_by_case.get(case,'dev')}_Z{parent}_to_Z{target}_pair{idx:02d}.jpg"
                render_pair(image_path, z1, z2, p1, p2, image_dir/name, scale,
                            rec["parent_transverse_cosine"], rec["target_transverse_cosine"])
    for name, rows in (("relation_audit.csv", relation_rows), ("slot_pair_audit.csv", slot_rows)):
        fields = list(rows[0]) if rows else []
        with (output/name).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if fields:
                writer.writeheader(); writer.writerows(rows)
    reciprocal_pairs = {(r["case"], min(int(r["parent_z"]), int(r["target_z"])),
                         max(int(r["parent_z"]), int(r["target_z"])))
                        for r in relation_rows if r["reciprocal_support"]}
    unique_slots = {}
    for row in slot_rows:
        unique_slots.setdefault(canonical_slot_key(row), row)
    summary = {
        "parent_z_examples": len(review),
        "parent_target_relations": len(relation_rows),
        "relations_with_reciprocal_persistent_support": sum(r["reciprocal_support"] for r in relation_rows),
        "unique_undirected_z_pairs_with_reciprocal_support": len(reciprocal_pairs),
        "unverified_slot_pair_combinations": len(slot_rows),
        "slot_pairs_transverse_at_both_z_ends": sum(r["transverse_at_both_ends"] for r in slot_rows),
        "unique_unverified_slot_pairs": len(unique_slots),
        "unique_slot_pairs_transverse_at_both_z_ends": sum(r["transverse_at_both_ends"] for r in unique_slots.values()),
        "exploratory_transverse_abs_cosine_max": transverse_max,
        "status": "audit_only_no_links_accepted",
        "warning": "Reciprocal texture support is not bundle identity or anatomical adjacency; no independent relation labels are available."
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    file_inputs = {"profiles": Path(profiles_path), "review_manifest": Path(review_path),
                   "z_objects": Path(z_path), "development_manifest": dev_manifest_path}
    image_hashes = {case: sha256(path) for case, path in case_image.items()
                    if case in {row["case"] for row in review}}
    (output/"input_manifest.json").write_text(json.dumps({
        "inputs": {k: {"path": str(v), "sha256": sha256(v)} for k, v in file_inputs.items()},
        "development_image_sha256": image_hashes,
        "scale": scale,
        "exploratory_transverse_abs_cosine_max": transverse_max,
        "status": "read_only_audit_of_existing_candidates"
    }, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--z-objects", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.profiles, args.review_manifest, args.z_objects,
                         args.inputs, args.output), indent=2))


if __name__ == "__main__":
    main()
