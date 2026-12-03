"""Prototype direct Z-midpoint linking within predicted myofibril components.

This is a visual/debugging pilot, not a validated sarcomere detector.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-8 else np.zeros_like(vector)


def angle_deg(a, b):
    return math.degrees(math.acos(float(np.clip(abs(np.dot(unit(a), unit(b))), 0, 1))))


def sample_segment(a, b, count=41):
    return np.linspace(np.asarray(a, float), np.asarray(b, float), count)


def get_region_id(points_xy, labels, image_size):
    width, height = image_size
    x = np.clip(np.rint(points_xy[:, 0] * labels.shape[1] / width).astype(int), 0, labels.shape[1] - 1)
    y = np.clip(np.rint(points_xy[:, 1] * labels.shape[0] / height).astype(int), 0, labels.shape[0] - 1)
    values, counts = np.unique(labels[y, x], return_counts=True)
    foreground = values != 0
    if not foreground.any():
        return 0, 0.0
    values, counts = values[foreground], counts[foreground]
    index = int(np.argmax(counts))
    return int(values[index]), float(counts[index] / counts.sum())


def build_z_nodes(prediction, z_class_id, min_area, labels, image_size):
    z_mask = prediction == z_class_id
    components, count = ndi.label(z_mask, structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(components.ravel())
    nodes = []
    for component_id in range(1, count + 1):
        if sizes[component_id] < min_area:
            continue
        yx = np.argwhere(components == component_id)
        xy = yx[:, ::-1].astype(float)
        center = xy.mean(axis=0)
        centered = xy - center
        covariance = centered.T @ centered / max(len(xy), 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        tangent = unit(eigenvectors[:, int(np.argmax(eigenvalues))])
        region, support = get_region_id(xy, labels, image_size)
        nodes.append({"id": len(nodes) + 1, "component_id": component_id,
                      "pixels_xy": xy, "center": center, "tangent": tangent,
                      "region": region, "region_support": support,
                      "area_px": int(sizes[component_id])})
    return nodes, components, count


def canonical_tangent(nodes):
    angles = np.array([math.atan2(n["tangent"][1], n["tangent"][0]) for n in nodes])
    c, s = np.cos(2 * angles).mean(), np.sin(2 * angles).mean()
    theta = 0.5 * math.atan2(s, c)
    return np.array([math.cos(theta), math.sin(theta)])


def propose_links(nodes, labels, image_size, min_distance, max_distance,
                  max_angle, min_component_support):
    groups = {}
    for node in nodes:
        if node["region"] and node["region_support"] >= min_component_support:
            groups.setdefault(node["region"], []).append(node)

    accepted = []
    audit = []
    for region_id, group in groups.items():
        if len(group) < 2:
            continue
        tangent = canonical_tangent(group)
        normal = np.array([-tangent[1], tangent[0]])
        ranked = {node["id"]: { -1: [], 1: [] } for node in group}
        for i, left in enumerate(group):
            for right in group[i + 1:]:
                delta = right["center"] - left["center"]
                distance = float(np.linalg.norm(delta))
                tangent_angle = angle_deg(left["tangent"], right["tangent"])
                normal_deviation = angle_deg(delta, normal)
                samples = sample_segment(left["center"], right["center"], max(20, int(distance / 4)))
                coverage_region, coverage = get_region_id(samples, labels, image_size)
                reasons = []
                if distance < min_distance or distance > max_distance:
                    reasons.append("distance")
                if tangent_angle > max_angle:
                    reasons.append("z_tangent_mismatch")
                if normal_deviation > max_angle:
                    reasons.append("not_across_z_normal")
                if coverage_region != region_id or coverage < min_component_support:
                    reasons.append("connector_leaves_component")
                record = {"z1": left["id"], "z2": right["id"], "component_id": region_id,
                          "distance_px": distance, "z_tangent_angle_deg": tangent_angle,
                          "normal_deviation_deg": normal_deviation,
                          "connector_component_id": coverage_region,
                          "connector_component_fraction": coverage,
                          "status": "rejected" if reasons else "eligible",
                          "reason": ";".join(reasons) if reasons else "nearest_neighbor_check_pending"}
                audit.append(record)
                if not reasons:
                    side = 1 if float(np.dot(delta, normal)) >= 0 else -1
                    ranked[left["id"]][side].append((distance, right["id"], record))
                    ranked[right["id"]][-side].append((distance, left["id"], record))

        nearest = {}
        for node_id, sides in ranked.items():
            for side, options in sides.items():
                if options:
                    nearest[(node_id, side)] = min(options, key=lambda item: item[0])[1]
        for record in audit:
            if record["component_id"] != region_id or record["status"] != "eligible":
                continue
            a, b = record["z1"], record["z2"]
            side = 1 if float(np.dot(next(n for n in group if n["id"] == b)["center"] -
                                     next(n for n in group if n["id"] == a)["center"], normal)) >= 0 else -1
            reciprocal = nearest.get((a, side)) == b and nearest.get((b, -side)) == a
            record["status"] = "selected" if reciprocal else "not_nearest_on_both_sides"
            record["reason"] = "mutual_nearest_in_component" if reciprocal else "not_mutual_nearest"
            if reciprocal:
                accepted.append(record)
    return accepted, audit, groups


def draw_panel(image, nodes, labels, z_mask, links, mode, title, display_radius):
    canvas = image.copy().convert("RGB")
    width, height = canvas.size
    if mode in {"components", "links"}:
        small = Image.fromarray(labels.astype(np.uint16))
        small = small.resize(canvas.size, Image.Resampling.NEAREST)
        ids = np.asarray(small, dtype=np.uint16)
        overlay = np.asarray(canvas).copy()
        palette = np.array([[0, 0, 0], [35, 210, 95], [250, 160, 30],
                            [80, 145, 255], [245, 70, 150], [170, 90, 230]], dtype=np.uint8)
        mask = ids > 0
        colors = palette[ids % len(palette)]
        overlay[mask] = (0.72 * overlay[mask] + 0.28 * colors[mask]).astype(np.uint8)
        canvas = Image.fromarray(overlay)

    if mode in {"z_mask", "links"}:
        yy, xx = np.ogrid[-display_radius:display_radius + 1,
                          -display_radius:display_radius + 1]
        footprint = xx * xx + yy * yy <= display_radius * display_radius
        thick = ndi.binary_dilation(z_mask, structure=footprint)
        base = np.asarray(canvas).copy()
        color = np.array([0, 245, 245], dtype=np.uint8)
        base[thick] = (0.30 * base[thick] + 0.70 * color).astype(np.uint8)
        canvas = Image.fromarray(base)

    draw = ImageDraw.Draw(canvas)
    if mode == "links":
        by_id = {node["id"]: node for node in nodes}
        for link in links:
            p1 = tuple(by_id[link["z1"]]["center"])
            p2 = tuple(by_id[link["z2"]]["center"])
            draw.line([p1, p2], fill=(255, 215, 0), width=7)
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            draw.text((mx + 4, my + 3), f"{link['z1']}-{link['z2']}", fill=(255, 255, 255),
                      stroke_width=2, stroke_fill=(20, 20, 20))
    for node in nodes:
        x, y = tuple(node["center"])
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    return canvas, title


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--z-class-id", type=int, default=10)
    parser.add_argument("--min-z-area", type=int, default=1)
    parser.add_argument("--display-dilation-radius", type=int, default=4)
    parser.add_argument("--components", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-distance", type=float, default=40)
    parser.add_argument("--max-distance", type=float, default=500)
    parser.add_argument("--max-angle", type=float, default=35)
    parser.add_argument("--min-component-support", type=float, default=0.7)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory must be new; refusing to overwrite")
    args.output.mkdir(parents=True)
    image = Image.open(args.image).convert("RGB")
    labels = np.asarray(Image.open(args.components), dtype=np.uint16)
    prediction = np.asarray(Image.open(args.prediction), dtype=np.uint8)
    if prediction.shape != (image.height, image.width):
        parser.error("Prediction mask dimensions must match the source image")
    z_mask = prediction == args.z_class_id
    Image.fromarray(z_mask.astype(np.uint8) * 255).save(args.output / "z_mask_class10_exact.png")
    yy, xx = np.ogrid[-args.display_dilation_radius:args.display_dilation_radius + 1,
                      -args.display_dilation_radius:args.display_dilation_radius + 1]
    display_footprint = xx * xx + yy * yy <= args.display_dilation_radius ** 2
    display_mask = ndi.binary_dilation(z_mask, structure=display_footprint)
    Image.fromarray(display_mask.astype(np.uint8) * 255).save(
        args.output / "z_mask_display_only_dilated.png")
    nodes, z_components, z_component_count = build_z_nodes(
        prediction, args.z_class_id, args.min_z_area, labels, image.size)
    links, audit, groups = propose_links(nodes, labels, image.size, args.min_distance,
                                         args.max_distance, args.max_angle,
                                         args.min_component_support)

    panels = [draw_panel(image, nodes, labels, z_mask, links, mode, title,
                         args.display_dilation_radius) for mode, title in [
        ("z_mask", "Actual Z-class mask, display-thickened only"),
        ("components", "Predicted connected components + actual Z mask"),
        ("links", "Direct links between mask-derived Z centroids")]]
    panel_w, panel_h = 820, 880
    sheet = Image.new("RGB", (panel_w * len(panels), panel_h), "white")
    draw_sheet = ImageDraw.Draw(sheet)
    for i, (panel, title) in enumerate(panels):
        panel.thumbnail((panel_w - 20, panel_h - 54))
        x0 = i * panel_w
        draw_sheet.text((x0 + 10, 8), title, fill="black")
        sheet.paste(panel, (x0 + 10, 40))
    sheet.save(args.output / "component_first_debug.png")

    with (args.output / "link_audit.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({key for row in audit for key in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit)
    summary = {
        "status": "experimental_geometry_only_not_anatomically_validated",
        "z_class_id": args.z_class_id,
        "z_mask_pixels": int(z_mask.sum()),
        "z_connected_components_raw": z_component_count,
        "z_components_used": len(nodes),
        "z_components_filtered_by_area": z_component_count - len(nodes),
        "z_min_area_px": args.min_z_area,
        "z_display_dilation_radius_px_visual_only": args.display_dilation_radius,
        "predicted_component_count": int(labels.max()),
        "z_component_assignments": {str(k): len(v) for k, v in groups.items()},
        "eligible_pair_count": sum(row["status"] in {"eligible", "selected", "not_nearest_on_both_sides"} for row in audit),
        "selected_direct_midpoint_links": len(links),
        "selected_links": [{k: row[k] for k in ("z1", "z2", "component_id", "distance_px",
                                                    "normal_deviation_deg", "connector_component_fraction")}
                           for row in links],
        "limitations": [
            "Component IDs come from an experimental region mask and may merge different myofibrils.",
            "No instance-level myofibril ground truth is available for this case.",
            "Z centers and directions are estimated from connected components in the predicted Z-class mask.",
            "Links are straight center-to-center hypotheses; they are not validated sarcomeres.",
            "Pixel distances are not micrometer-calibrated measurements.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
