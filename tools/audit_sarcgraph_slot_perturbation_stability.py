"""Test local Z-slot hypotheses under mild intensity changes, without accepting links."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from audit_sarcgraph_two_ended_slot_reciprocity import (
    eligible, persistent_runs, slot_point, transverse_score,
)
from pilot_sarcgraph_local_z_slot_support import profile_case


VARIANTS = ("original", "brightness_0.9", "contrast_0.8", "contrast_1.2",
            "gamma_0.9", "gamma_1.1")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def transform(image, name):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    if name == "original":
        return Image.fromarray(gray.astype(np.uint8))
    if name.startswith("brightness_"):
        value = float(name.split("_")[1])
        changed = gray * value
    elif name.startswith("contrast_"):
        value = float(name.split("_")[1])
        changed = (gray-gray.mean())*value + gray.mean()
    elif name.startswith("gamma_"):
        value = float(name.split("_")[1])
        changed = np.power(np.clip(gray/255., 0., 1.), value)*255.
    else:
        raise ValueError(f"Unknown intensity transform: {name}")
    return Image.fromarray(np.clip(changed, 0, 255).astype(np.uint8))


def profile_index(rows):
    return {(int(row["z_id"]), round(float(row["arc_grid_px"]), 7)): row for row in rows}


def candidate_relations(review):
    out = []
    for item in review:
        for target in (int(v) for v in item["neighbors"].split(",") if v):
            out.append((item["case"], int(item["parent_z"]), target, item["development_id"]))
    return out


def support_sets(rows_by_z, relations, zmap, scale=.25, transverse_max=.65):
    run_map = {key: persistent_runs(rows) for key, rows in rows_by_z.items()}
    relation_result = {}
    for case, parent, target, dev in relations:
        source = [run for run in run_map.get((case, parent), [])
                  if int(run[0]["best_neighbor"]) == target]
        reciprocal = [run for run in run_map.get((case, target), [])
                      if int(run[0]["best_neighbor"]) == parent]
        passing = []
        if source and reciprocal:
            for run1 in source:
                p1, arc1 = slot_point(zmap[case][parent], run1, scale)
                for run2 in reciprocal:
                    p2, arc2 = slot_point(zmap[case][target], run2, scale)
                    c1 = transverse_score(p1, p2, zmap[case][parent])
                    c2 = transverse_score(p1, p2, zmap[case][target])
                    if c1 <= transverse_max and c2 <= transverse_max:
                        key = (case, min(parent, target), max(parent, target),
                               round(arc1 if parent < target else arc2, 3),
                               round(arc2 if parent < target else arc1, 3))
                        passing.append(key)
        relation_result[(case, parent, target)] = {
            "source_support": bool(source), "target_reciprocal_support": bool(reciprocal),
            "reciprocal": bool(source and reciprocal), "transverse_pair_count": len(passing),
            "passing_slot_keys": passing,
        }
    unique_reciprocal = {(case, min(parent, target), max(parent, target))
                         for (case, parent, target), res in relation_result.items()
                         if res["reciprocal"]}
    unique_passing = {slot for res in relation_result.values() for slot in res["passing_slot_keys"]}
    return relation_result, unique_reciprocal, unique_passing


def run(profiles_path, review_path, candidates_path, z_path, inputs_dir, output,
        scale=.25, transverse_max=.65):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    output.mkdir(parents=True)
    inputs_dir = Path(inputs_dir)
    baseline_rows = read_csv(profiles_path)
    review = read_csv(review_path)
    candidates, zrows = read_csv(candidates_path), read_csv(z_path)
    relations = candidate_relations(review)
    focus_by_case = defaultdict(set)
    for case, parent, target, _ in relations:
        focus_by_case[case].update((parent, target))
    edges_by_case, z_by_case = defaultdict(list), defaultdict(list)
    for row in candidates:
        if row["case"] in focus_by_case:
            edges_by_case[row["case"]].append(row)
    for row in zrows:
        if row["case"] in focus_by_case:
            z_by_case[row["case"]].append(row)
    sample_manifest = json.loads((inputs_dir/"manifest.json").read_text(encoding="utf-8"))
    dev_by_case = {s["sample_id"]: s["development_id"] for s in sample_manifest["samples"]}
    base_by_case = defaultdict(list)
    for row in baseline_rows:
        if int(row["z_id"]) in focus_by_case.get(row["case"], set()):
            base_by_case[row["case"]].append(row)

    transforms_audit, position_audit, relation_audit = [], [], []
    case_paths = {case: inputs_dir/dev_by_case[case]/"image.jpg" for case in focus_by_case}
    baseline_results = {}
    for variant in VARIANTS:
        all_rows, transform_profiles = [], defaultdict(list)
        for case, path in sorted(case_paths.items()):
            with Image.open(path) as original:
                changed = transform(original, variant)
            rows = profile_case(case, changed, z_by_case[case], edges_by_case[case], scale=scale)
            rows = [row for row in rows if int(row["z_id"]) in focus_by_case[case]]
            all_rows.extend(rows)
            for row in rows:
                transform_profiles[(case, int(row["z_id"]))].append(row)
        winners_equal = eligible_both = eligible_union = 0
        base_index_by_case = {case: profile_index(rows) for case, rows in base_by_case.items()}
        for row in all_rows:
            key = (int(row["z_id"]), round(float(row["arc_grid_px"]), 7))
            base = base_index_by_case[row["case"]].get(key)
            if base is None:
                continue
            same = int(base["best_neighbor"]) == int(row["best_neighbor"])
            base_ok, variant_ok = eligible(base), eligible(row)
            winners_equal += int(same)
            eligible_both += int(same and base_ok and variant_ok)
            eligible_union += int(base_ok or variant_ok)
            position_audit.append({
                "variant": variant, "case": row["case"], "z_id": row["z_id"],
                "arc_grid_px": row["arc_grid_px"], "baseline_best_neighbor": base["best_neighbor"],
                "variant_best_neighbor": row["best_neighbor"], "winner_unchanged": same,
                "baseline_eligible": base_ok, "variant_eligible": variant_ok,
            })
        relation_result, reciprocal, passing = support_sets(transform_profiles, relations,
                                                              {case: {int(r["particle"]): r for r in rows}
                                                               for case, rows in z_by_case.items()},
                                                              scale, transverse_max)
        for (case, parent, target), result in relation_result.items():
            relation_audit.append({"variant": variant, "case": case,
                                   "development_id": dev_by_case[case],
                                   "parent_z": parent, "target_z": target,
                                   "source_support": result["source_support"],
                                   "target_reciprocal_support": result["target_reciprocal_support"],
                                   "reciprocal": result["reciprocal"],
                                   "transverse_slot_pair_count": result["transverse_pair_count"]})
        n = len(all_rows)
        transforms_audit.append({
            "variant": variant, "focused_z_profiles": len(transform_profiles),
            "sample_positions": n, "winner_unchanged_vs_saved_baseline": winners_equal/max(n, 1),
            "both_baseline_and_variant_eligible_and_same_winner": eligible_both,
            "positions_eligible_in_baseline_or_variant": eligible_union,
            "relations_with_source_support": sum(x["source_support"] for x in relation_result.values()),
            "directed_relations_with_reciprocal_support": sum(x["reciprocal"] for x in relation_result.values()),
            "unique_undirected_reciprocal_pairs": len(reciprocal),
            "unique_slot_pairs_passing_both_end_geometry": len(passing),
        })
        baseline_results[variant] = {"reciprocal": reciprocal,
                                     "passing_slots": passing}
    stable_reciprocal = set.intersection(*(set(v["reciprocal"]) for v in baseline_results.values()))
    stable_transverse_slots = set.intersection(*(set(v["passing_slots"]) for v in baseline_results.values()))
    union_reciprocal = set.union(*(set(v["reciprocal"]) for v in baseline_results.values()))
    with (output/"transform_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(transforms_audit[0]))
        writer.writeheader(); writer.writerows(transforms_audit)
    for name, rows in (("position_stability.csv", position_audit),
                       ("relation_stability.csv", relation_audit)):
        with (output/name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary = {
        "cases": len(case_paths), "parent_z_examples": len(review),
        "directed_parent_target_relations": len(relations), "intensity_variants": list(VARIANTS),
        "thresholds_inherited_from_exploratory_pilot": {"quality": .1, "score": .1,
                                                        "margin": .05, "min_run": 3,
                                                        "transverse_abs_cosine_max": transverse_max},
        "variant_summaries": transforms_audit,
        "unique_reciprocal_pairs_present_in_every_variant": sorted(map(str, stable_reciprocal)),
        "union_unique_reciprocal_pairs_across_variants": sorted(map(str, union_reciprocal)),
        "transverse_slot_pairs_present_in_every_variant": sorted(map(str, stable_transverse_slots)),
        "warning": "Photometric stability is not anatomical correctness; no relation labels are available, and no link is accepted.",
    }
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    input_files = {"saved_profiles": Path(profiles_path), "review_manifest": Path(review_path),
                   "candidate_pool": Path(candidates_path), "z_objects": Path(z_path),
                   "development_manifest": inputs_dir/"manifest.json"}
    (output/"input_manifest.json").write_text(json.dumps({
        "inputs": {name: {"path": str(path), "sha256": sha256(path)}
                   for name, path in input_files.items()},
        "development_images": {case: {"path": str(path), "sha256": sha256(path)}
                               for case, path in case_paths.items()},
        "transform_definitions": {
            "brightness_0.9": "multiply grayscale intensity by 0.9",
            "contrast_0.8/1.2": "scale deviations around image mean",
            "gamma_0.9/1.1": "power transform on grayscale normalized to [0,1]",
        },
        "scope": "four cases implicated by ten frozen local-slot hypotheses; no model retraining",
    }, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--z-objects", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.profiles, args.review_manifest, args.candidates,
                         args.z_objects, args.inputs, args.output), indent=2))


if __name__ == "__main__":
    main()
