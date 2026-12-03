"""Verify completeness and readable image headers of a DeepLab batch delivery."""
import argparse
import csv
import json
from pathlib import Path
from PIL import Image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--expected',type=int,default=500)
    a=p.parse_args();root=a.root
    prov=json.loads((root/'provenance.json').read_text())
    with (root/'manifest.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    if not prov['complete'] or len(rows)!=a.expected or prov['images']!=a.expected:raise ValueError('incomplete manifest')
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('duplicate samples')
    folders={'raw_masks':('.png','L'),'post_masks':('.png','L'),
             'raw_overlays':('.jpg','RGB'),'post_overlays':('.jpg','RGB'),'post_colors':('.png','RGB')}
    for folder,(ext,mode) in folders.items():
        expected={r['sample_id']+ext for r in rows}
        if {f.name for f in (root/folder).glob('*'+ext)}!=expected:raise ValueError('incomplete '+folder)
        for r in rows:
            with Image.open(root/folder/(r['sample_id']+ext)) as image:
                if image.size!=(int(r['width']),int(r['height'])) or image.mode!=mode:
                    raise ValueError('incorrect dimensions or mode')
                image.verify()
    info=dict(complete=True,images=len(rows),verified_files=len(rows)*len(folders),
              unified_components=sum(int(r['unified_count']) for r in rows),
              rf_refinements=sum(int(r['refined_count']) for r in rows),
              caveat='File and pairing checks only; no clinical accuracy assessment.')
    (root/'verification.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2))


if __name__=='__main__':main()
