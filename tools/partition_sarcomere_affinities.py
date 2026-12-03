"""Research signed-affinity partition: keep old Z, vary local instance assignment.

Mutex-Watershed-style sorted attraction/repulsion using NetworkX UnionFind.
Independent research implementation; not the official affogato implementation.
"""
import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from pilot_sarcomere_weak_relations import OFFSETS, digest


def signed_partition(foreground, affinity, offsets):
    h,w = foreground.shape
    if affinity.shape != (len(offsets),h,w) or not np.isfinite(affinity).all() or np.any((affinity < 0)|(affinity > 1)):
        raise ValueError('Finite probability channels matching foreground required')
    nodes = np.flatnonzero(foreground)
    forest = nx.utils.UnionFind(nodes.tolist())
    mutex = {int(n):set() for n in nodes}
    edges = []
    for k,(dy,dx) in enumerate(offsets):
        if dy < 0 or dx < 0 or (dy == 0 and dx == 0):
            raise ValueError('Nonnegative, nonzero offsets required')
        if dy >= h or dx >= w:
            continue
        source = foreground[:h-dy,:w-dx]
        target = foreground[dy:,dx:]
        for row,col in np.argwhere(source&target):
            score = float(affinity[k,row,col])
            if score == .5:
                continue
            a,b = int(row*w+col),int((row+dy)*w+col+dx)
            edges.append((abs(2*score-1),a,b,score > .5))
    counts = dict(attractive_merged=0, repulsive_added=0, attractive_rejected=0)
    # Explicit deterministic tie order; tie policy can affect ambiguous partitions.
    for _,a,b,attractive in sorted(edges,key=lambda e:(-e[0],e[3],e[1],e[2])):
        ra,rb = forest[a],forest[b]
        if ra == rb:
            continue
        if not attractive:
            mutex[ra].add(rb);mutex[rb].add(ra)
            counts['repulsive_added'] += 1
        elif any(forest[m] == rb for m in mutex[ra]) or any(forest[m] == ra for m in mutex[rb]):
            counts['attractive_rejected'] += 1
        else:
            combined = mutex[ra]|mutex[rb]
            forest.union(ra,rb)
            root = forest[ra]
            mutex[root] = combined
            counts['attractive_merged'] += 1
    roots = {}
    labels = np.zeros((h,w),np.uint16)
    for node in nodes:
        root = forest[int(node)]
        roots.setdefault(root,len(roots)+1)
        labels.flat[node] = roots[root]
    return labels,counts


def color_overlay(image,labels,z):
    labels = np.asarray(Image.fromarray(labels).resize(image.size,Image.Resampling.NEAREST))
    rgb = np.array(image).copy()
    for label in np.unique(labels[labels > 0]):
        color = np.random.default_rng(int(label)).integers(35,245,size=3)
        mask = labels == label
        rgb[mask] = (.7*rgb[mask]+.3*color).astype(np.uint8)
    rgb[z] = [0,220,230]
    return Image.fromarray(rgb)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():p.error('Fresh output required')
    a.output.mkdir(parents=True)
    manifest = json.loads((a.data/'manifest.json').read_text())
    rows = sorted(manifest['rois'],key=lambda r:r['roi_id'])
    with np.load(a.result/'em_frozen_encoder_probabilities.npz') as f:
        if f['roi_ids'].tolist() != [r['roi_id'] for r in rows]:raise ValueError('ROI order mismatch')
        probabilities = f['probabilities']
    records = []
    for i,row in enumerate(rows):
        directory = a.data/row['roi_id']
        for name,expected in row['files_sha256'].items():
            if digest(directory/name) != expected:raise ValueError('ROI source modified')
        image = Image.open(directory/'raw.png').convert('RGB')
        old = np.asarray(Image.open(directory/'model_bundle_CANDIDATE.tif').resize((96,96),Image.Resampling.NEAREST))
        new,audit = signed_partition(old > 0,probabilities[i,2:],OFFSETS)
        Image.fromarray(new).save(a.output/f"{row['roi_id']}_candidate_instances.tif")
        z = np.array(Image.open(directory/'model_semantic_CANDIDATE.png')) == 10
        panels = [(image,'Raw TEM'),(color_overlay(image,old,z),'Old candidate IDs + unchanged old Z'),
                  (color_overlay(image,new,z),'Learned signed partition + unchanged old Z')]
        size = image.width
        sheet = Image.new('RGB',(size*3,size+48),'white')
        for j,(panel,title) in enumerate(panels):
            sheet.paste(panel,(j*size,48));ImageDraw.Draw(sheet).text((j*size+8,10),row['roi_id']+': '+title,fill='black')
        sheet.save(a.output/f"{row['roi_id']}_partition.jpg",quality=92)
        areas = np.bincount(new.ravel())[1:]
        records.append(dict(roi_id=row['roi_id'],case_group=row['case_group'],
            old_unique_ids=int(len(np.unique(old[old > 0]))),new_candidate_ids=len(areas),
            singleton_ids=int((areas == 1).sum()),foreground_grid_pixels=int((new > 0).sum()),
            largest_instance_fraction=float(areas.max()/areas.sum()) if areas.size else None,
            old_z_preserved=True,partition_audit=audit,
            instance_sha256=digest(a.output/f"{row['roi_id']}_candidate_instances.tif")))
    output = dict(records=records,source_probabilities_sha256=digest(a.result/'em_frozen_encoder_probabilities.npz'),
        script_sha256=digest(__file__),complete=True,promoted_to_production=False,
        anatomical_reliability_verified=False,
        limitations=['Fixed old predicted foreground support: this does not repair missing foreground',
            'Research implementation not cross-validated with official affogato',
            'Affinity trained on old uncorrected identities; changes are candidates, not proven corrections',
            'No instance removed to improve appearance; singleton/large-merge failures recorded',
            'No long sequence or physical sarcomere measurement inferred from these masks'])
    (a.output/'report.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(dict(rois=len(records),new_ids=[r['new_candidate_ids'] for r in records])))


if __name__ == '__main__':main()
