"""Matched development diagnostics, including rare cross-ID negatives and old Z."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import torch

from pilot_sarcomere_weak_relations import digest, metrics, targets, OFFSETS
from sarcomere_relation_losses import pair_subtypes


def binary_summary(pred, truth, valid):
    tp = int((pred & truth & valid).sum())
    fp = int((pred & ~truth & valid).sum())
    fn = int((~pred & truth & valid).sum())
    tn = int((~pred & ~truth & valid).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,
        dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        recall=tp/(tp+fn) if tp+fn else None,
        specificity=tn/(tn+fp) if tn+fp else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--experiments',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Fresh output required')
    a.output.mkdir(parents=True)
    manifest = json.loads((a.data/'manifest.json').read_text())
    source = json.loads((a.baseline/'report.json').read_text())
    rows = sorted(manifest['rois'],key=lambda r:r['roi_id'])
    truth, valid, ids = [], [], []
    old_z = []
    for row in rows:
        directory = a.data/row['roi_id']
        for name,expected in row['files_sha256'].items():
            if digest(directory/name) != expected:
                raise ValueError('ROI source changed')
        t,v,identity = targets(np.array(Image.open(directory/'physician_partial_semantic.png')),
                              np.array(Image.open(directory/'model_bundle_CANDIDATE.tif')),z_all_known=True)
        truth.append(t);valid.append(v);ids.append(identity)
        z = np.array(Image.open(directory/'model_semantic_CANDIDATE.png')) == 10
        old_z.append(z.reshape(96,8,96,8).max((1,3)))
    truth,valid = np.stack(truth),np.stack(valid)
    groups = pair_subtypes(torch.tensor(np.stack(ids).astype(np.int64)),OFFSETS).numpy()
    ix = [i for i,r in enumerate(rows) if r['case_group'] in source['validation_case_groups']]
    old_summary = binary_summary(np.stack(old_z)[ix],truth[ix,1] > .5,valid[ix,1])
    summary, files = [], {}
    directories = [('v2_baseline',a.baseline)]+[(p.name,p) for p in sorted(a.experiments.glob('v3_*')) if p.is_dir()]
    for name,directory in directories:
        report = json.loads((directory/'report.json').read_text())
        if report['source_manifest_sha256'] != source['source_manifest_sha256'] or report['validation_case_groups'] != source['validation_case_groups']:
            raise ValueError('Experiment input/split mismatch')
        if digest(directory/'source_used.py') != report['script_sha256']:
            raise ValueError('Actual source snapshot mismatch')
        with np.load(directory/'em_frozen_encoder_probabilities.npz') as data:
            if data['roi_ids'].tolist() != [r['roi_id'] for r in rows]:
                raise ValueError('Probability/ROI order mismatch')
            prob = data['probabilities']
        zstats = binary_summary(prob[ix,1] >= .5,truth[ix,1] > .5,valid[ix,1])
        pair_results = {}
        for k,category in enumerate(['same_foreground','different_foreground_ids','foreground_background']):
            mask = valid[ix,2:]&(groups[ix] == k)
            pair_results[category] = binary_summary(prob[ix,2:] >= .5,truth[ix,2:] > .5,mask)
        item = dict(run=name,z_dice=zstats['dice'],z_recall=zstats['recall'],z_specificity=zstats['specificity'],
            z_predicted_fraction=float((prob[ix,1] >= .5).mean()),
            different_id_negative_pairs=pair_results['different_foreground_ids']['tn']+pair_results['different_foreground_ids']['fp'],
            different_id_rejection=pair_results['different_foreground_ids']['specificity'],
            foreground_background_rejection=pair_results['foreground_background']['specificity'],
            same_id_acceptance=pair_results['same_foreground']['recall'],
            prior=report.get('estimated_z_prior'),subtypes=pair_results)
        summary.append(item)
        files[name] = dict(report_sha256=digest(directory/'report.json'),
            probabilities_sha256=digest(directory/'em_frozen_encoder_probabilities.npz'),
            heads_sha256={f.name:digest(f) for f in directory.glob('*_head.pt')})
        if name == 'v3_combined':
            for i in ix:
                directory_roi = a.data/rows[i]['roi_id']
                raw = Image.open(directory_roi/'raw.png').convert('RGB')
                physician = np.array(Image.open(directory_roi/'physician_partial_semantic.png'))
                doctor_panel = np.array(raw).copy()
                z = physician == 10
                other = (physician > 0)&(physician < 14)&~z
                doctor_panel[z & ~ndi.binary_erosion(z)] = [30,235,60]
                doctor_panel[other & ~ndi.binary_erosion(other)] = [230,40,180]
                old = np.array(Image.open(directory_roi/'model_semantic_CANDIDATE.png')) == 10
                new = np.array(Image.fromarray(prob[i,1]).resize(raw.size,Image.Resampling.BILINEAR)) >= .5
                panels = [(raw,'Raw TEM'),(Image.fromarray(doctor_panel),'Partial physician labels: Z green / known other pink')]
                for mask,title,color in [(old,'Old Z prediction',[0,220,230]),(new,'PU + subtype balance: Z candidate',[255,100,30])]:
                    rgb = np.array(raw).copy()
                    rgb[mask] = (.5*rgb[mask]+.5*np.array(color)).astype(np.uint8)
                    panels.append((Image.fromarray(rgb),title))
                size=raw.width
                sheet = Image.new('RGB',(size*2,(size+44)*2),'white')
                for j,(panel,title) in enumerate(panels):
                    x,y = (j%2)*size,(j//2)*(size+44)
                    sheet.paste(panel,(x,y+44));ImageDraw.Draw(sheet).text((x+8,y+8),rows[i]['roi_id']+': '+title,fill='black')
                sheet.save(a.output/(rows[i]['roi_id']+'_old_new_with_labels.jpg'),quality=92)
    csv_rows = [{k:v for k,v in row.items() if k != 'subtypes'} for row in summary]
    with (a.output/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    result = dict(runs=summary,old_z_same_grid_partial_metrics=old_summary,
        scope='Repeated development diagnostics on partial and candidate labels, NOT anatomy accuracy',
        input_sha256=files,script_sha256=digest(__file__),promoted_to_production=False,
        limitations=['Cross-ID negatives derive from uncorrected old IDs; not independent cross-bundle GT',
            'Pooled Z grid diagnostics differ from native pixel metrics',
            'No segmentation-to-graph deployment or validated whole-myofibril instance reconstructed'])
    (a.output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(runs=csv_rows,old_z=old_summary)))


if __name__ == '__main__':
    main()
