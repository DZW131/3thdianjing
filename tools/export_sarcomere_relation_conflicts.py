"""Export a small blank review queue of learned/old-ID conflicts, not truth."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from pilot_sarcomere_weak_relations import digest,targets,OFFSETS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Fresh output required')
    a.output.mkdir(parents=True)
    manifest=json.loads((a.data/'manifest.json').read_text())
    report=json.loads((a.result/'report.json').read_text())
    rows=sorted(manifest['rois'],key=lambda r:r['roi_id'])
    with np.load(a.result/'em_frozen_encoder_probabilities.npz') as f:
        if f['roi_ids'].tolist()!=[r['roi_id'] for r in rows]:raise ValueError('ROI order mismatch')
        probability=f['probabilities']
    candidates={'old_same_learned_split':[],'old_different_learned_merge':[]}
    for i,row in enumerate(rows):
        if row['case_group'] in report['validation_case_groups']:continue
        directory=a.data/row['roi_id']
        annotation=np.array(Image.open(directory/'physician_partial_semantic.png'))
        region=np.array(Image.open(directory/'model_bundle_CANDIDATE.tif'))
        _,valid,ids=targets(annotation,region,z_all_known=True)
        h,w=ids.shape
        for k,(dy,dx) in enumerate(OFFSETS):
            src,dst=ids[:h-dy,:w-dx],ids[dy:,dx:]
            foreground=(src>0)&(dst>0)&(src!=65535)&(dst!=65535)&valid[k+2,:h-dy,:w-dx]
            scores=probability[i,k+2,:h-dy,:w-dx]
            for category,mask in [('old_same_learned_split',foreground&(src==dst)&(scores<.5)),
                                  ('old_different_learned_merge',foreground&(src!=dst)&(scores>=.5))]:
                locations=np.argwhere(mask)
                if not len(locations):continue
                ranked=sorted(locations.tolist(),key=lambda rc:float(scores[tuple(rc)]) if 'split' in category else -float(scores[tuple(rc)]))
                r,c=ranked[0]
                candidates[category].append(dict(roi_id=row['roi_id'],case_group=row['case_group'],
                    category=category,row=r,col=c,dy=dy,dx=dx,old_id1=int(src[r,c]),old_id2=int(dst[r,c]),
                    learned_affinity=float(scores[r,c]),strength=float(abs(scores[r,c]-.5))))
    selected=[]
    for category,items in candidates.items():
        # One edge per ROI per category, at most six; no holdout data selected.
        seen=set()
        for item in sorted(items,key=lambda r:(-r['strength'],r['roi_id'],r['row'],r['col'])):
            if item['roi_id'] in seen:continue
            seen.add(item['roi_id']);selected.append(item)
            if len(seen)==6:break
    review=[]
    for index,item in enumerate(selected):
        image=Image.open(a.data/item['roi_id']/'raw.png').convert('RGB')
        x,y=(item['col']+.5)*8,(item['row']+.5)*8
        x2,y2=x+item['dx']*8,y+item['dy']*8
        left,top=max(0,int(min(x,x2))-110),max(0,int(min(y,y2))-110)
        right,bottom=min(image.width,int(max(x,x2))+111),min(image.height,int(max(y,y2))+111)
        crop=image.crop((left,top,right,bottom))
        draw=ImageDraw.Draw(crop)
        draw.line((x-left,y-top,x2-left,y2-top),fill='#ffdb30',width=2)
        for xx,yy in [(x,y),(x2,y2)]:
            draw.ellipse((xx-left-4,yy-top-4,xx-left+4,yy-top+4),outline='#ff44aa',width=2)
        crop.thumbnail((600,600))
        sheet=Image.new('RGB',(600,660),'white')
        # Preserve geometry; never stretch a rectangular context into a square.
        display=crop.resize((round(crop.width*min(600/crop.width,600/crop.height)),
                             round(crop.height*min(600/crop.width,600/crop.height))))
        sheet.paste(display,((600-display.width)//2,60+(600-display.height)//2))
        draw=ImageDraw.Draw(sheet)
        draw.text((8,8),f"{item['roi_id']} {item['category']}",fill='black')
        draw.text((8,28),'Old IDs and model disagree. Same local bundle? YES / NO / UNCERTAIN',fill='black')
        name=f'conflict_{index:02d}.jpg';sheet.save(a.output/name,quality=92)
        review.append({**item,'crop':name,'reviewer':'','decision':'','notes':'',
                       'point1_roi_xy':json.dumps([x,y]),'point2_roi_xy':json.dumps([x2,y2])})
    if review:
        with (a.output/'review.csv').open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(review[0]));writer.writeheader();writer.writerows(review)
    (a.output/'manifest.json').write_text(json.dumps(dict(count=len(review),reviewed=0,
        selection='Training cases only; strongest conflict per ROI/category, up to six each',
        source_probabilities_sha256=digest(a.result/'em_frozen_encoder_probabilities.npz'),
        script_sha256=digest(__file__),warning='Neither old identities nor network disagreements establish truth'),indent=2))
    print(json.dumps(dict(cards=len(review),reviewed=0)))


if __name__=='__main__':main()
