"""Research-only audit of Z centerlines, texture orientation, periodicity and phase.

This tool does not train or replace the production Z-line model. Period and phase
are emitted only when an exact-image-hash accepted scale calibration is present.
All outputs are exploratory fields, not anatomical ground truth.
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
from skimage.morphology import skeletonize


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def structure_tensor(gray: np.ndarray, derivative_sigma: float = 2.0,
                     integration_sigma: float = 10.0):
    smooth = ndi.gaussian_filter(gray.astype(np.float32), derivative_sigma)
    gy, gx = np.gradient(smooth)
    jxx = ndi.gaussian_filter(gx * gx, integration_sigma)
    jxy = ndi.gaussian_filter(gx * gy, integration_sigma)
    jyy = ndi.gaussian_filter(gy * gy, integration_sigma)
    theta_gradient = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    # The gradient normal is perpendicular to elongated texture; use its tangent
    # as a weak myofibril-axis hypothesis, not as a segmented fiber identity.
    theta_axis = (theta_gradient + np.pi / 2 + np.pi) % np.pi
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-8)
    return theta_axis.astype(np.float32), np.clip(coherence, 0, 1).astype(np.float32)


def centered_patch(array: np.ndarray, cy: int, cx: int, size: int) -> np.ndarray:
    half = size // 2
    y0, x0 = cy - half, cx - half
    pad_top, pad_left = max(0, -y0), max(0, -x0)
    pad_bottom = max(0, y0 + size - array.shape[0])
    pad_right = max(0, x0 + size - array.shape[1])
    if any((pad_top, pad_bottom, pad_left, pad_right)):
        array = np.pad(array, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="reflect")
        y0 += pad_top
        x0 += pad_left
    return array[y0:y0 + size, x0:x0 + size]


def periodic_patch(gray_patch: np.ndarray, um_per_pixel: float,
                   min_period_um: float, max_period_um: float):
    """Estimate the dominant spatial-frequency period in a calibrated patch."""
    if um_per_pixel is None or not np.isfinite(um_per_pixel) or um_per_pixel <= 0:
        raise ValueError("an accepted positive um_per_pixel calibration is required")
    size = gray_patch.shape[0]
    highpass = gray_patch.astype(np.float32) - ndi.gaussian_filter(gray_patch, 12.0)
    highpass -= highpass.mean()
    window = np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)
    spectrum = np.fft.fft2(highpass * window)
    power = np.fft.fftshift(np.abs(spectrum) ** 2)
    if float(power.max()) <= 1e-8:
        return None
    fy = np.fft.fftshift(np.fft.fftfreq(size))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(size))[None, :]
    frequency = np.sqrt(fx * fx + fy * fy)
    min_frequency = um_per_pixel / max_period_um
    max_frequency = um_per_pixel / min_period_um
    band = (frequency >= min_frequency) & (frequency <= max_frequency)
    band[size // 2, size // 2] = False
    if not band.any():
        return None
    power[~band] = 0
    py, px = np.unravel_index(int(np.argmax(power)), power.shape)
    fy_peak, fx_peak = float(fy[py, 0]), float(fx[0, px])
    frequency_peak = float(np.hypot(fx_peak, fy_peak))
    if frequency_peak <= 0:
        return None
    period_px = 1.0 / frequency_peak
    peak = float(power[py, px])
    local = np.zeros_like(band)
    y0, y1 = max(0, py - 2), min(size, py + 3)
    x0, x1 = max(0, px - 2), min(size, px + 3)
    local[y0:y1, x0:x1] = True
    local &= band
    total_band_power = float(power[band].sum()) + 1e-8
    confidence = float(power[local].sum() / total_band_power)
    frequency_edge = min(abs(frequency_peak - min_frequency), abs(max_frequency - frequency_peak))
    boundary_peak = frequency_edge <= max(2.0 / size, 0.04 * (max_frequency - min_frequency))
    angle = float(np.arctan2(fy_peak, fx_peak) % np.pi)
    return {
        "period_px": period_px,
        "period_um": period_px * um_per_pixel,
        "axis_angle_rad": angle,
        "peak_corr": peak,
        "periodicity_score": confidence,
        "spectral_peak_fraction_5x5": confidence,
        "frequency_band_boundary_peak": bool(boundary_peak),
    }


def phase_proxy(gray_patch: np.ndarray, period_px: float, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Narrow-band analytic phase and amplitude for visual diagnosis only."""
    h, w = gray_patch.shape
    highpass = gray_patch.astype(np.float32) - ndi.gaussian_filter(gray_patch, 8.0)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    target_fx = np.cos(angle) / max(period_px, 2.0)
    target_fy = np.sin(angle) / max(period_px, 2.0)
    bandwidth = max(1.5 / max(h, w), 0.18 / max(period_px, 2.0))
    mask = np.exp(-0.5 * (((fx - target_fx) / bandwidth) ** 2
                           + ((fy - target_fy) / bandwidth) ** 2))
    analytic = np.fft.ifft2(np.fft.fft2(highpass) * mask * 2)
    phase = np.angle(analytic).astype(np.float32)
    amplitude = np.abs(analytic).astype(np.float32)
    return phase, amplitude


def color_angle(angle: np.ndarray, valid: np.ndarray) -> np.ndarray:
    hue = np.mod(angle, np.pi) / np.pi
    value = np.clip(valid, 0, 1)
    hsv = np.stack([hue, np.ones_like(hue), value], axis=-1)
    # Vectorized HSV-to-RGB, with six hue sectors.
    h6 = hsv[..., 0] * 6
    sector = np.floor(h6).astype(int) % 6
    f = h6 - np.floor(h6)
    p = hsv[..., 2] * (1 - hsv[..., 1])
    q = hsv[..., 2] * (1 - f * hsv[..., 1])
    t = hsv[..., 2] * (1 - (1 - f) * hsv[..., 1])
    choices = np.stack([
        np.stack([hsv[..., 2], t, p], -1), np.stack([q, hsv[..., 2], p], -1),
        np.stack([p, hsv[..., 2], t], -1), np.stack([p, q, hsv[..., 2]], -1),
        np.stack([t, p, hsv[..., 2]], -1), np.stack([hsv[..., 2], p, q], -1),
    ], axis=-2)
    rgb = np.take_along_axis(choices, sector[..., None, None], axis=-2)[..., 0, :]
    return np.clip(rgb * 255, 0, 255).astype(np.uint8)


def overlay_contours(gray: np.ndarray, mask: np.ndarray, centerline: np.ndarray) -> Image.Image:
    base = np.uint8(np.clip(gray * 255, 0, 255))
    rgb = np.repeat(base[..., None], 3, axis=2)
    edge = mask ^ ndi.binary_erosion(mask)
    rgb[edge] = (0, 230, 220)
    rgb[centerline] = (255, 80, 30)
    return Image.fromarray(rgb)


def color_scalar(values: np.ndarray, valid: np.ndarray, vmin: float, vmax: float) -> Image.Image:
    x = np.clip((values - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    rgb = np.stack([x, 0.25 + 0.65 * (1 - np.abs(2 * x - 1)), 1 - x], axis=-1)
    rgb[~valid] = 0
    return Image.fromarray(np.uint8(np.clip(rgb * 255, 0, 255)))


def write_case(case_dir: Path, sample: dict, calibration: dict | None,
               output_dir: Path, patch_size: int, stride: int,
               min_period_um: float, max_period_um: float):
    image_path = case_dir / "image.jpg"
    annotation_path = case_dir / "annotation.png"
    prediction_path = case_dir / "prediction.png"
    image_hash = sha256(image_path)
    if image_hash != sample["sha256"]["image"]:
        raise ValueError(f"image hash mismatch for {case_dir.name}")
    gray_u8 = np.asarray(Image.open(image_path).convert("L"))
    gray = gray_u8.astype(np.float32) / 255.0
    annotation = np.asarray(Image.open(annotation_path))
    prediction = np.asarray(Image.open(prediction_path))
    if gray.shape != annotation.shape or gray.shape != prediction.shape:
        raise ValueError(f"shape mismatch for {case_dir.name}")
    pred_z = prediction == 10
    known_z = annotation == 10
    centerline = skeletonize(pred_z)
    distance = ndi.distance_transform_edt(pred_z)
    local_width = 2 * distance
    labels, component_count = ndi.label(pred_z, structure=np.ones((3, 3), dtype=np.uint8))
    component_widths = [float(np.median(local_width[labels == idx]))
                        for idx in range(1, component_count + 1) if np.sum(labels == idx) >= 5]

    theta, coherence = structure_tensor(gray)
    scale = None
    if calibration and calibration.get("status") == "auto_consensus" and calibration.get("um_per_pixel"):
        scale = float(calibration["um_per_pixel"])
    period = np.full(gray.shape, np.nan, dtype=np.float32)
    period_score = np.full(gray.shape, np.nan, dtype=np.float32)
    phase = np.full(gray.shape, np.nan, dtype=np.float32)
    phase_amp = np.full(gray.shape, np.nan, dtype=np.float32)
    tile_rows = []
    if scale:
        centers_y = list(range(stride // 2, gray.shape[0], stride))
        centers_x = list(range(stride // 2, gray.shape[1], stride))
        core = stride // 2
        for cy in centers_y:
            for cx in centers_x:
                patch = centered_patch(gray, cy, cx, patch_size)
                result = periodic_patch(patch, scale, min_period_um, max_period_um)
                if not result:
                    continue
                tensor_tangent = float(theta[cy, cx])
                tensor_normal = (tensor_tangent + np.pi / 2) % np.pi
                angle_delta = abs((result["axis_angle_rad"] - tensor_normal + np.pi / 2) % np.pi - np.pi / 2)
                coherent_period = (not result["frequency_band_boundary_peak"]
                                   and result["periodicity_score"] >= 0.12
                                   and float(coherence[cy, cx]) >= 0.10
                                   and angle_delta <= np.deg2rad(40))
                result["periodic_candidate"] = bool(coherent_period)
                am = np.zeros((0,), dtype=np.float32)
                if coherent_period:
                    phase_patch, amp_patch = phase_proxy(patch, result["period_px"], result["axis_angle_rad"])
                    y0, y1 = max(0, cy - core), min(gray.shape[0], cy + core)
                    x0, x1 = max(0, cx - core), min(gray.shape[1], cx + core)
                    py0 = patch_size // 2 - (cy - y0)
                    px0 = patch_size // 2 - (cx - x0)
                    ph = phase_patch[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
                    am = amp_patch[py0:py0 + (y1 - y0), px0:px0 + (x1 - x0)]
                    period[y0:y1, x0:x1] = result["period_um"]
                    period_score[y0:y1, x0:x1] = result["periodicity_score"]
                    phase[y0:y1, x0:x1] = ph
                    phase_amp[y0:y1, x0:x1] = am
                tile_rows.append({
                    "development_id": case_dir.name,
                    "center_y": cy,
                    "center_x": cx,
                    **result,
                    "tensor_tangent_angle_rad": tensor_tangent,
                    "tensor_normal_angle_rad": tensor_normal,
                    "axis_disagreement_rad": angle_delta,
                    "tensor_coherence": float(coherence[cy, cx]),
                    "phase_amplitude_mean": float(np.mean(am)) if am.size else "",
                    "interpretation": "candidate only; phase proxy emitted only after heuristic quality gates",
                })

    case_out = output_dir / case_dir.name
    case_out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(case_out / "fields.npz", z_mask=pred_z.astype(np.uint8),
                        z_centerline=centerline.astype(np.uint8), z_local_width=local_width.astype(np.float32),
                        texture_axis_rad=theta, texture_coherence=coherence,
                        period_um=period, periodicity_score=period_score,
                        phase_proxy_rad=phase, phase_amplitude=phase_amp)

    source = Image.open(image_path).convert("RGB")
    panels = [overlay_contours(gray, pred_z, centerline), Image.fromarray(color_angle(theta, coherence)),
              color_scalar(coherence, np.ones_like(coherence, bool), 0, 1)]
    if scale:
        valid = np.isfinite(period)
        panels += [color_scalar(period, valid, min_period_um, max_period_um),
                   color_scalar(period_score, valid, 0, 1),
                   color_scalar((phase + np.pi) / (2 * np.pi), np.isfinite(phase), 0, 1)]
    else:
        panels += [Image.new("RGB", gray_u8.shape[::-1], "black")] * 3
    thumb_w, thumb_h = 640, 640
    canvas = Image.new("RGB", (thumb_w * 3, (thumb_h + 36) * 2), "white")
    labels_txt = ["Predicted Z + centerline", "Texture tangent (hue)", "Tensor coherence",
                  "Dominant spectral period (um)", "Local spectral peak fraction", "Phase proxy (not Z-calibrated)"]
    for i, (panel, label) in enumerate(zip(panels, labels_txt)):
        panel = panel.resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        x, y = (i % 3) * thumb_w, (i // 3) * (thumb_h + 36)
        canvas.paste(panel, (x, y + 36))
        ImageDraw.Draw(canvas).text((x + 8, y + 8), label if scale or i < 3 else f"{label} (no accepted scale)", fill="black")
    canvas.save(case_out / "field_overview.jpg", quality=92)
    if tile_rows:
        with (case_out / "tile_fields.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tile_rows[0]))
            writer.writeheader()
            writer.writerows(tile_rows)

    known_skel = skeletonize(known_z)
    known_count = int(known_skel.sum())
    nearby = ndi.distance_transform_edt(~pred_z) <= 8
    cover = float(np.mean(nearby[known_skel])) if known_count else None
    summary = {
        "development_id": case_dir.name,
        "case_group": sample["case"],
        "image_sha256": image_hash,
        "annotation_sha256": sha256(annotation_path),
        "prediction_sha256": sha256(prediction_path),
        "calibration_status": calibration.get("status") if calibration else "no_exact_hash_match",
        "um_per_pixel": scale,
        "shape": list(gray.shape),
        "annotated_z_pixels_non_exhaustive": int(known_z.sum()),
        "predicted_z_pixels": int(pred_z.sum()),
        "predicted_z_components_8_connected": int(component_count),
        "predicted_z_centerline_pixels": int(centerline.sum()),
        "predicted_component_median_width_px_p50": float(np.median(component_widths)) if component_widths else None,
        "predicted_component_median_width_px_p90": float(np.percentile(component_widths, 90)) if component_widths else None,
        "known_annotated_z_centerline_coverage_within_8px": cover,
        "known_annotation_scope": "partial, non-exhaustive; not a full false-positive evaluation",
        "period_tiles_total": len(tile_rows),
        "period_tiles_accepted": int(sum(bool(r["periodic_candidate"]) for r in tile_rows)),
        "period_um_median": float(np.nanmedian(period)) if np.isfinite(period).any() else None,
        "periodicity_score_median": float(np.nanmedian(period_score)) if np.isfinite(period_score).any() else None,
        "phase_status": ("local sinusoidal proxy in heuristic-pass tiles only; arbitrary tile phase, not Z-calibrated"
                         if scale and any(bool(r["periodic_candidate"]) for r in tile_rows)
                         else "no_tile_passed_periodicity_quality_gates" if scale
                         else "skipped_no_accepted_exact_scale"),
        "field_status": "exploratory; no anatomical adjacency ground truth",
    }
    (case_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary, tile_rows


def run(inputs: Path, calibration_path: Path, output: Path, patch_size: int = 1024,
        stride: int = 512, min_period_um: float = 0.5, max_period_um: float = 2.5):
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    manifest = json.loads((inputs / "manifest.json").read_text(encoding="utf-8"))
    calibrations = {}
    with calibration_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            calibrations[row.get("image_sha256", "")] = row
    output.mkdir(parents=True)
    summaries, all_tiles = [], []
    for sample in manifest["samples"]:
        dev = sample["development_id"]
        cal = calibrations.get(sample["sha256"]["image"])
        # Reject any calibration row that is not exact-hash and accepted.
        if cal and cal.get("image_sha256") != sample["sha256"]["image"]:
            cal = None
        summary, tiles = write_case(inputs / dev, sample, cal, output, patch_size, stride,
                                    min_period_um, max_period_um)
        summaries.append(summary)
        all_tiles.extend(tiles)
    with (output / "case_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    if all_tiles:
        with (output / "tile_fields.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(all_tiles[0]))
            writer.writeheader()
            writer.writerows(all_tiles)
    (output / "run_manifest.json").write_text(json.dumps({
        "inputs": str(inputs), "input_manifest_sha256": sha256(inputs / "manifest.json"),
        "calibration_csv": str(calibration_path), "calibration_csv_sha256": sha256(calibration_path),
        "patch_size": patch_size, "stride": stride,
        "period_range_um": [min_period_um, max_period_um],
        "cases": summaries,
        "limitations": [
            "Only eight cached development images; not full dataset inference.",
            "Physician Z labels are partial and non-exhaustive.",
            "Accepted scales require exact image SHA-256 match; uncalibrated cases skip physical period/phase.",
            "Structure tensor and Fourier peaks can follow unrelated TEM texture.",
            "A periodic tile requires an interior spectral peak, adequate local peak concentration, tensor coherence and orientation agreement; thresholds are exploratory.",
            "Phase is a local sinusoidal proxy with arbitrary tile phase; it is not a detected Z phase.",
            "No learned or rule-derived link is validated as anatomical adjacency.",
        ],
    }, indent=2), encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("outputs/research/sarcgraph_development_inputs"))
    parser.add_argument("--calibration", type=Path, default=Path("outputs/mito_doctor_quant_20261029/scale_first_pass/calibration.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--min-period-um", type=float, default=0.5)
    parser.add_argument("--max-period-um", type=float, default=2.5)
    args = parser.parse_args()
    if args.patch_size < 128 or args.stride < 32 or args.stride > args.patch_size:
        parser.error("require patch-size >=128 and 32 <= stride <= patch-size")
    rows = run(args.inputs, args.calibration, args.output, args.patch_size, args.stride,
               args.min_period_um, args.max_period_um)
    print(f"processed={len(rows)} output={args.output}")
    print(f"calibrated={sum(r['um_per_pixel'] is not None for r in rows)}")


if __name__ == "__main__":
    main()
