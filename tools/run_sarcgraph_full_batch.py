"""Run the original SarcGraph detector on paired 2D image/mask datasets."""
import argparse
import contextlib
import csv
import io
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from skimage.measure import label, regionprops


def objects_from_mask(mask, class_id, min_area):
    rows = []
    for region in regionprops(label(mask == class_id, connectivity=2)):
        if region.area < min_area or len(region.coords) < 2:
            continue
        center = region.coords.mean(axis=0)
        _, _, vectors = np.linalg.svd(region.coords - center, full_matrices=False)
        axis = vectors[0]
        projection = (region.coords - center) @ axis
        p1 = center + projection.min() * axis
        p2 = center + projection.max() * axis
        rows.append(dict(
            frame=0, x=float(center[0]), y=float(center[1]),
            p1_x=float(p1[0]), p1_y=float(p1[1]),
            p2_x=float(p2[0]), p2_y=float(p2[1]),
            particle=len(rows), area_px=int(region.area),
            touches_border=bool(np.any(region.coords == 0) or
                np.any(region.coords[:, 0] == mask.shape[0] - 1) or
                np.any(region.coords[:, 1] == mask.shape[1] - 1))))
    return pd.DataFrame(rows, columns=[
        'frame', 'x', 'y', 'p1_x', 'p1_y', 'p2_x', 'p2_y',
        'particle', 'area_px', 'touches_border'])


def render_overlay(image, mask, objects, pairs, output, max_side=1280):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    h, w = mask.shape
    scale = min(1.0, max_side / max(h, w))
    fig, ax = plt.subplots(figsize=(9, 9 * h / w), dpi=120)
    ax.imshow(image)
    if np.any(mask == 10):
        ax.contour(mask == 10, levels=[0.5], colors=['cyan'], linewidths=0.55)
    for edge in pairs:
        a, b = objects.iloc[edge['z1']], objects.iloc[edge['z2']]
        ax.plot([a.y, b.y], [a.x, b.x], color='yellow', linewidth=0.8)
    for obj in objects.itertuples():
        ax.text(obj.y, obj.x, str(obj.particle), fontsize=4, color='red')
    ax.set_title('Original SarcGraph: cyan=predicted Z components; yellow=candidate links (unverified)')
    ax.axis('off')
    fig.tight_layout(pad=0.2)
    fig.savefig(output, dpi=120, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    if scale < 1.0:
        with Image.open(output) as rendered:
            rendered.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            rendered.convert('RGB').save(output, quality=88, optimize=True)
    else:
        with Image.open(output) as rendered:
            rendered.convert('RGB').save(output, quality=88, optimize=True)


def write_contact_sheets(records, overlay_dir, output_dir, per_sheet=16):
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, label_h, cols = 300, 330, 28, 4
    font = ImageFont.load_default()
    with (output_dir / 'case_index.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['index', 'case', 'objects', 'candidate_pairs', 'status'])
        writer.writeheader()
        for idx, rec in enumerate(records):
            writer.writerow(dict(index=idx, **{k: rec.get(k, '') for k in ('case', 'objects', 'candidate_pairs', 'status')}))
    for start in range(0, len(records), per_sheet):
        chunk = records[start:start + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new('RGB', (cols * cell_w, rows * (cell_h + label_h)), 'white')
        draw = ImageDraw.Draw(sheet)
        for i, rec in enumerate(chunk):
            x, y = (i % cols) * cell_w, (i // cols) * (cell_h + label_h)
            parts = rec['case'].split('__')
            short_case = f"{parts[0]} / {parts[-1]}"
            draw.text((x + 3, y + 4), f"{short_case} | Z={rec['objects']} L={rec['candidate_pairs']}", fill='black', font=font)
            path = overlay_dir / rec['case'] / 'candidate_overlay.jpg'
            if path.exists():
                with Image.open(path) as im:
                    im.thumbnail((cell_w, cell_h), Image.Resampling.LANCZOS)
                    sheet.paste(im.convert('RGB'), (x + (cell_w - im.width) // 2, y + label_h))
        sheet.save(output_dir / f'contact_{start // per_sheet:03d}.jpg', quality=88, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sarcgraph-source', type=Path, required=True)
    parser.add_argument('--z-class', type=int, default=10)
    parser.add_argument('--min-area', type=int, default=4)
    parser.add_argument('--min-length-px', type=float, default=20)
    parser.add_argument('--max-length-px', type=float, default=400)
    parser.add_argument('--expected-length-px', type=float, default=150)
    parser.add_argument('--max-overlay-side', type=int, default=1280)
    parser.add_argument('--rebuild-contact-sheets', action='store_true')
    args = parser.parse_args()
    if args.rebuild_contact_sheets:
        if not args.output.is_dir() or not (args.output / 'per_image_summary.csv').is_file():
            parser.error('--rebuild-contact-sheets requires an existing result directory.')
        records = pd.read_csv(args.output / 'per_image_summary.csv').fillna('').to_dict('records')
        write_contact_sheets(records, args.output / 'overlays', args.output / 'contact_sheets_reviewable')
        print(f'Rebuilt {math.ceil(len(records) / 16)} reviewable contact sheets for {len(records)} images.')
        return
    if args.output.exists():
        parser.error(f'Output must not exist: {args.output}')
    if not args.sarcgraph_source.is_dir():
        parser.error('SarcGraph source directory does not exist.')
    if not 0 <= args.min_length_px < args.expected_length_px < args.max_length_px:
        parser.error('Require min length < expected length < max length.')

    image_map = {p.stem: p for p in args.images.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff'}}
    mask_map = {p.stem: p for p in args.masks.iterdir() if p.is_file() and p.suffix.lower() in {'.png', '.tif', '.tiff'}}
    if not image_map or set(image_map) != set(mask_map):
        missing_masks = sorted(set(image_map) - set(mask_map))[:10]
        missing_images = sorted(set(mask_map) - set(image_map))[:10]
        parser.error(f'Image/mask stems must match; missing masks={missing_masks}, missing images={missing_images}')

    sys.path.insert(0, str(args.sarcgraph_source.resolve()))
    from sarcgraph import SarcGraph

    class EmptySafeSarcGraph(SarcGraph):
        def _process_sarcomeres(self, graph, tracked_zdiscs):
            if graph.number_of_edges() == 0:
                return pd.DataFrame(columns=['frame', 'sarc_id', 'zdiscs', 'x', 'y', 'length', 'width', 'angle'])
            return super()._process_sarcomeres(graph, tracked_zdiscs)

    args.output.mkdir(parents=True)
    overlay_dir = args.output / 'overlays'
    overlay_dir.mkdir()
    records, all_pairs, all_objects, failures = [], [], [], []
    ordered_cases = sorted(image_map)
    for index, case in enumerate(ordered_cases, 1):
        try:
            with Image.open(image_map[case]) as im:
                image = np.asarray(im.convert('RGB'))
            with Image.open(mask_map[case]) as im:
                mask = np.asarray(im)
            if mask.ndim != 2 or image.shape[:2] != mask.shape:
                raise ValueError(f'image/mask dimensions differ: {image.shape[:2]} vs {mask.shape}')
            objects = objects_from_mask(mask, args.z_class, args.min_area)
            edges = []
            if len(objects) >= 2:
                with contextlib.redirect_stdout(io.StringIO()):
                    sg = EmptySafeSarcGraph(input_type='image', output_dir=str(args.output),
                        save_output=False, num_neighbors=min(3, len(objects) - 1))
                    sg.config.max_sarc_length = max(args.max_length_px, 30.0)
                    sg.config.avg_sarc_length = args.expected_length_px
                    sg.config.max_sarc_length = args.max_length_px
                    sg.config.min_sarc_length = args.min_length_px
                    sarcs, graphs = sg.sarcomere_detection(tracked_zdiscs=objects.copy())
                for graph in graphs:
                    for u, v in graph.edges:
                        z1 = int(graph.nodes[u]['particle_id'])
                        z2 = int(graph.nodes[v]['particle_id'])
                        length = float(np.linalg.norm(graph.nodes[u]['pos'] - graph.nodes[v]['pos']))
                        edges.append(dict(case=case, z1=z1, z2=z2, length_px=length,
                                          status='candidate_requires_review'))
            paired = {edge[key] for edge in edges for key in ('z1', 'z2')}
            for row in objects.to_dict('records'):
                row.update(case=case, has_candidate_pair=row['particle'] in paired)
                all_objects.append(row)
            all_pairs.extend(edges)
            rec = dict(case=case, objects=len(objects), candidate_pairs=len(edges),
                       unpaired_objects=len(objects) - len(paired), status='ok')
            records.append(rec)
            case_dir = overlay_dir / case
            case_dir.mkdir()
            render_overlay(image, mask, objects, edges, case_dir / 'candidate_overlay.jpg', args.max_overlay_side)
            if index % 25 == 0 or index == len(ordered_cases):
                print(f'[{index}/{len(ordered_cases)}] {case}: Z={len(objects)} links={len(edges)}', flush=True)
        except Exception as exc:
            failures.append(dict(case=case, error=str(exc), traceback=traceback.format_exc()))
            records.append(dict(case=case, objects=0, candidate_pairs=0, unpaired_objects=0,
                                status='failed', error=str(exc)))
            print(f'[{index}/{len(ordered_cases)}] FAILED {case}: {exc}', flush=True)

    pd.DataFrame(records).to_csv(args.output / 'per_image_summary.csv', index=False)
    pd.DataFrame(all_objects).to_csv(args.output / 'z_objects.csv', index=False)
    pd.DataFrame(all_pairs, columns=['case', 'z1', 'z2', 'length_px', 'status']).to_csv(args.output / 'candidate_pairs.csv', index=False)
    (args.output / 'failures.json').write_text(json.dumps(failures, indent=2), encoding='utf-8')
    summary = dict(
        images=len(ordered_cases), completed=len(records) - len(failures), failed=len(failures),
        images_with_links=sum(r['candidate_pairs'] > 0 for r in records),
        total_z_components=sum(r['objects'] for r in records),
        total_candidate_links=sum(r['candidate_pairs'] for r in records),
        parameters=dict(z_class=args.z_class, min_area=args.min_area,
                        min_length_px=args.min_length_px, expected_length_px=args.expected_length_px,
                        max_length_px=args.max_length_px, max_overlay_side=args.max_overlay_side),
        note='Original SarcGraph sarcomere_detection candidates on baseline predicted Z masks; no region-path or constrained-graph postprocessing. Candidate edges are unverified, lengths are pixels, not biological ground truth.')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    write_contact_sheets(records, overlay_dir, args.output / 'contact_sheets')
    readme = f'''# 原始 SarcGraph 全量推理结果\n\n- 图像数：{summary['images']}；成功：{summary['completed']}；失败：{summary['failed']}。\n- 有候选连接图像：{summary['images_with_links']}。\n- 候选 Z 连通域：{summary['total_z_components']}；候选连接：{summary['total_candidate_links']}。\n- 输入：既有 DeepLab 肌节基线预测 mask，Z 类别 {args.z_class}；原图与 mask 按文件名配对。\n- 方法：调用上游 SarcGraph `sarcomere_detection`；不使用后来的区域路径、MILP/约束优化、区域先验或额外连线后处理。\n- 参数：最小 Z 面积 {args.min_area}px；候选距离 {args.min_length_px}-{args.max_length_px}px；期望长度 {args.expected_length_px}px。未按每图标尺校准。\n- 输出：`overlays/` 每图候选图；`contact_sheets_reviewable/` 为16图缩略总览（完整图像ID见`case_index.csv`）；`per_image_summary.csv`、`z_objects.csv`、`candidate_pairs.csv`、`summary.json`。\n\n黄色线仅表示 SarcGraph 候选，不是医生确认的肌节；未连接的图也保留。当前缺少完整结构关系真值，不能据此宣称连接准确率或可靠完整建模。\n'''
    (args.output / 'README.md').write_text(readme, encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
