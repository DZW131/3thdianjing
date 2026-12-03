"""Audit a published 3D Z-disc instance table and build stable link proposals."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from public_sarcomere_geometry import DEFAULT_SWEEP, parameter_stability_edges


def _vector(value, components):
    if components == 3 and isinstance(value, str) and value.lstrip().startswith("["):
        try:
            parsed = ast.literal_eval(value)
            arr = np.asarray(parsed, dtype=float)
        except (ValueError, SyntaxError):
            arr = np.fromstring(value.strip("[]"), sep=" ", dtype=float)
    else:
        arr = np.asarray(ast.literal_eval(value), dtype=float)
    if arr.shape != (components,) or not np.all(np.isfinite(arr)):
        raise ValueError("invalid vector in public Z-disc table")
    return arr


def _components(node_count, edges):
    parent = list(range(node_count))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in edges:
        a, b = find(int(edge["node_i"])), find(int(edge["node_j"]))
        if a != b:
            parent[b] = a
    counts = {}
    for node in range(node_count):
        root = find(node)
        counts[root] = counts.get(root, 0) + 1
    return sorted((n for n in counts.values() if n > 1), reverse=True)


def _graph_stats(node_count, edges):
    components = _components(node_count, edges)
    degrees = np.zeros(node_count, dtype=int)
    for edge in edges:
        degrees[int(edge["node_i"])] += 1
        degrees[int(edge["node_j"])] += 1
    linked_nodes = int(np.count_nonzero(degrees))
    return {
        "edge_count": len(edges),
        "linked_nodes": linked_nodes,
        "isolated_nodes": node_count - linked_nodes,
        "nontrivial_component_count": len(components),
        "largest_component_nodes": int(components[0] if components else 0),
        "max_degree": int(degrees.max(initial=0)),
    }


def run(csv_path, output_path, voxel_size_um=(0.011, 0.011, 0.050)):
    csv_path, output_path = Path(csv_path), Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"use a fresh output directory: {output_path}")
    table = pd.read_csv(csv_path)
    required = {"ID", "Pixels", "ZDiscs", "Centroid", "PC3_ROT"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"public instance table missing columns: {sorted(missing)}")

    centers_vox = np.stack([_vector(v, 3) for v in table["Centroid"]])
    normals = np.stack([_vector(v, 3) for v in table["PC3_ROT"]])
    # Upstream model code stores voxel sizes in nanometres: 11 x 11 x 50.
    voxel_size_um = np.asarray(voxel_size_um, dtype=float)
    if voxel_size_um.shape != (3,) or np.any(voxel_size_um <= 0):
        raise ValueError("voxel_size_um must contain three positive values")
    centers_um = centers_vox * voxel_size_um
    rows = parameter_stability_edges(centers_um, normals)
    source_repo = csv_path.parents[1]
    source_commit = None
    git_head = source_repo / ".git" / "HEAD"
    if git_head.exists():
        import subprocess
        source_commit = subprocess.run(
            ["git", "-C", str(source_repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()

    output_path.mkdir(parents=True)
    nodes = pd.DataFrame({
        "source_id": table["ID"].astype(int),
        "pixels": table["Pixels"].astype(int),
        "normalized_zdisc_units": table["ZDiscs"].astype(int),
        "x_um": centers_um[:, 0], "y_um": centers_um[:, 1], "z_um": centers_um[:, 2],
        "normal_x": normals[:, 0], "normal_y": normals[:, 1], "normal_z": normals[:, 2],
    })
    nodes.to_csv(output_path / "public_zdisc_nodes.csv", index=False)
    candidates = pd.DataFrame(rows)
    if candidates.empty:
        candidates = pd.DataFrame(columns=["node_i", "node_j", "support", "support_count",
                                           "settings_count", "axial_i_um", "axial_j_um",
                                           "axial_mean_um", "lateral_i_um", "lateral_j_um",
                                           "normal_angle_deg"])
    if not candidates.empty:
        source_ids = table["ID"].astype(int).to_numpy()
        candidates.insert(2, "source_id_i", source_ids[candidates.node_i.to_numpy(dtype=int)])
        candidates.insert(3, "source_id_j", source_ids[candidates.node_j.to_numpy(dtype=int)])
    candidates.to_csv(output_path / "candidate_edges.csv", index=False)
    stable = candidates[candidates.support >= 0.75].copy()
    stable.to_csv(output_path / "stable_candidate_edges.csv", index=False)

    stable_records = stable.to_dict("records")
    threshold_rows = []
    for threshold in (0.5, 0.75, 0.9):
        selected = candidates[candidates.support >= threshold].to_dict("records")
        threshold_rows.append({"support_threshold": threshold,
                               **_graph_stats(len(table), selected)})
    pd.DataFrame(threshold_rows).to_csv(output_path / "support_threshold_graph_stats.csv", index=False)
    stable_stats = _graph_stats(len(table), stable_records)
    summary = {
        "dataset": "Murray et al., Cardiac myofibril networks induce shear stress",
        "dataset_doi": "10.26188/31883983",
        "source_repository": "https://github.com/CellSMB/CardiacMyofibrilsInduceShearStress",
        "source_repository_commit": source_commit,
        "source_csv": str(csv_path),
        "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "geometry_helper_sha256": hashlib.sha256(
            (Path(__file__).parent / "public_sarcomere_geometry.py").read_bytes()).hexdigest(),
        "source_instance_count": int(len(table)),
        "summed_instance_voxels": int(table["Pixels"].sum()),
        "voxel_size_um": voxel_size_um.tolist(),
        "voxel_scale_source": "selected explicitly; see report for 10x source discrepancy",
        "parameter_sweep": {k: list(v) for k, v in DEFAULT_SWEEP.items()},
        "settings_count": int(len(DEFAULT_SWEEP["max_axial_um"]) *
                              len(DEFAULT_SWEEP["max_lateral_um"]) *
                              len(DEFAULT_SWEEP["max_normal_angle_deg"])),
        "candidate_edge_count_support_ge_0_5": int((candidates.support >= 0.5).sum()),
        "candidate_edge_count_support_ge_0_75": int(len(stable)),
        "candidate_edge_count_support_ge_0_9": int((candidates.support >= 0.9).sum()),
        "support_ge_0_75_axial_separation_median_um": float(stable.axial_mean_um.median()) if len(stable) else None,
        "support_ge_0_75_lateral_offset_median_um": float(
            np.maximum(stable.lateral_i_um, stable.lateral_j_um).median()) if len(stable) else None,
        "stable_graph_linked_nodes": stable_stats["linked_nodes"],
        "stable_graph_isolated_nodes": stable_stats["isolated_nodes"],
        "stable_graph_component_count": stable_stats["nontrivial_component_count"],
        "stable_graph_largest_component_nodes": stable_stats["largest_component_nodes"],
        "max_stable_graph_degree": stable_stats["max_degree"],
        "interpretation": "geometry-stable Z-disc adjacency proposals; not annotated myofibril identity or validated sarcomere links",
        "limitations": [
            "Public CSV contains predicted/corrected 3D Z-disc instance geometry, not raw paired image crops or ground-truth adjacency.",
            "Stability is fraction of hand-defined geometry settings, not probability or anatomical accuracy.",
            "The source is sheep SBF-EM and does not establish transfer to human cardiomyopathy TEM.",
            "No new image model was trained and no project production model or mask was changed.",
            "The 0.75 support cutoff is a conservative reporting tier, not a learned or clinically validated threshold.",
        ],
    }
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    ax = axes[0]
    ax.scatter(centers_um[:, 0], centers_um[:, 1], s=4, c="#777777", alpha=0.55)
    for r in candidates.itertuples():
        if r.support < 0.75:
            continue
        i, j = int(r.node_i), int(r.node_j)
        color = "#006C59" if r.support >= 0.9 else "#25A18E" if r.support >= 0.75 else "#DA8B00"
        ax.plot(centers_um[[i, j], 0], centers_um[[i, j], 1], color=color,
                linewidth=0.6 + 1.2 * r.support, alpha=0.20 + 0.75 * r.support)
    ax.set_title("Published 3D Z-disc geometry\nadjacency proposals (48 settings)")
    ax.set_xlabel("X (µm)")
    ax.set_ylabel("Y (µm)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.15)

    ax = axes[1]
    if not candidates.empty:
        colors = np.where(candidates.support >= 0.75, "#008C72", "#DA8B00")
        ax.scatter(candidates.axial_mean_um, candidates.normal_angle_deg,
                   c=colors, s=12 + candidates.support * 24, alpha=0.65)
    ax.set_title("Candidate-edge support across 48 settings")
    ax.set_xlabel("Mean projected separation (µm)")
    ax.set_ylabel("Inter-instance normal angle (degrees)")
    ax.grid(alpha=0.2)
    fig.savefig(output_path / "public_zdisc_geometry_consensus.png", dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True,
                        help="path to the upstream rot_norm_whole.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size-um", type=float, nargs=3,
                        default=[0.011, 0.011, 0.050], metavar=("X", "Y", "Z"),
                        help="voxel spacing in microns; defaults to core upstream constants")
    args = parser.parse_args()
    print(json.dumps(run(args.csv, args.output, args.voxel_size_um), indent=2))


if __name__ == "__main__":
    main()
