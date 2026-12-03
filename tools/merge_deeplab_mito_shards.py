"""Validate and combine non-overlapping DeepLab batch shards using hard links."""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--shards',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('output must be new')
    with (a.input/'samples.csv').open(encoding='utf-8-sig',newline='') as f:samples=list(csv.DictReader(f))
    expected={r['sample_id']:r for r in samples}
    if len(expected)!=len(samples):raise ValueError('duplicate source sample')
    records={};metadata=[];indices=set()
    for shard in a.shards:
        prov=json.loads((shard/'provenance.json').read_text())
        if not prov['complete'] or prov['shard_count']!=len(a.shards):raise ValueError('incomplete shard')
        if prov['shard_index'] in indices:raise ValueError('duplicate shard index')
        indices.add(prov['shard_index']);metadata.append(prov)
        with (shard/'manifest.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        if len(rows)!=prov['images']:raise ValueError('shard count mismatch')
        for r in rows:
            sid=r['sample_id']
            if sid in records or sid not in expected:raise ValueError('duplicate or unexpected sample')
            if r['jpeg_sha256']!=expected[sid]['jpeg_sha256'] or r['tif_sha256']!=expected[sid]['tif_sha256']:
                raise ValueError('source hash mismatch')
            records[sid]=(r,shard)
    if set(records)!=set(expected) or indices!=set(range(len(a.shards))):raise ValueError('missing sample or shard')
    for key in ('checkpoint_sha256','rf_sha256','method','class_ids','colors'):
        if any(m[key]!=metadata[0][key] for m in metadata):raise ValueError('inconsistent provenance: '+key)
    folders={'raw_masks':'.png','post_masks':'.png','raw_overlays':'.jpg','post_overlays':'.jpg','post_colors':'.png'}
    for sid,(row,shard) in records.items():
        for folder,ext in folders.items():
            if not (shard/folder/(sid+ext)).is_file():raise ValueError('missing result: '+sid)
    a.output.mkdir(parents=True)
    for folder in folders:(a.output/folder).mkdir()
    for sid,(row,shard) in records.items():
        for folder,ext in folders.items():os.link(shard/folder/(sid+ext),a.output/folder/(sid+ext))
    ordered=[records[r['sample_id']][0] for r in samples]
    with (a.output/'manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=ordered[0]);w.writeheader();w.writerows(ordered)
    meta=dict(metadata[0],images=len(records),shard_count=len(a.shards),shard_index=None,
              merged_from=[s.name for s in a.shards],complete=True)
    (a.output/'provenance.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(dict(complete=True,images=len(records),files=len(records)*len(folders)),indent=2))


if __name__=='__main__':main()
