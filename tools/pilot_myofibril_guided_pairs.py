"""Compare fixed existing Z hypotheses with corridor support; no segmentation retraining."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from sarcgraph_texture import texture_fields
from myofibril_path_support import path_support

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,required=True);p.add_argument('--nodes',type=Path,required=True);p.add_argument('--pairs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Use a fresh output directory')
    a.output.mkdir(parents=True);summary=[];review=[]
    manifest=json.loads((a.inputs/'manifest.json').read_text())
    for sample in manifest['samples']:
        dev=sample['development_id'];image=Image.open(a.inputs/dev/'image.jpg').convert('RGB')
        objects=pd.read_csv(a.nodes/dev/'prediction/z_objects.csv')
        pairs=pd.read_csv(a.pairs/f'{dev}_alternative_candidates.csv')
        pairs=pairs[pairs.normal_neighbor_selected==True].copy()
        fields=texture_fields(np.array(image),scales=(6.,12.))
        audit=[]
        for e in pairs.to_dict('records'):
            nodes=objects.iloc[[int(e['z1']),int(e['z2'])]][['x','y']].to_numpy()
            e.update(path_support(nodes[0],nodes[1],fields));audit.append(e)
            review.append(dict(development_id=dev,z1=int(e['z1']),z2=int(e['z2']),path_status=e['path_status'],same_bundle='',adjacent_z='',cross_bundle_error='',comment=''))
        table=pd.DataFrame(audit,columns=list(pairs.columns)+['path_status','path_coverage','path_max_gap','path_conflict'])
        table.to_csv(a.output/f'{dev}_pair_audit.csv',index=False)
        counts=table.path_status.value_counts().to_dict()
        summary.append(dict(development_id=dev,original_selected=len(pairs),supported=counts.get('supported_proxy',0),conflict=counts.get('direction_conflict_proxy',0),uncertain=counts.get('uncertain_proxy',0)))
        panels=[]
        for guided in [False,True]:
            im=image.copy();d=ImageDraw.Draw(im)
            for r in objects.itertuples():d.line([(r.p1_y,r.p1_x),(r.p2_y,r.p2_x)],fill='cyan',width=2)
            for e in audit:
                pts=objects.iloc[[int(e['z1']),int(e['z2'])]]
                color=('#39E56B' if e['path_status']=='supported_proxy' else '#F24B4B' if e['path_status']=='direction_conflict_proxy' else '#FFD34E') if guided else '#FFFFFF'
                d.line(list(zip(pts.y,pts.x)),fill=color,width=3)
            im.thumbnail((760,760));panel=Image.new('RGB',(780,820),'white');panel.paste(im,(10,45))
            ImageDraw.Draw(panel).text((10,12),f'{dev}: '+('path support; green/support red/conflict yellow/uncertain' if guided else 'fixed Z nodes + original geometry pairs'),fill='black')
            panels.append(panel)
        combined=Image.new('RGB',(1560,820),'white');combined.paste(panels[0],(0,0));combined.paste(panels[1],(780,0));combined.save(a.output/f'{dev}_comparison.png')
        coherence,vr,vc=fields[0];angle=(np.arctan2(vr,vc)%np.pi)/np.pi
        hsv=np.stack([angle*255,np.clip(coherence,0,1)*255,np.ones_like(angle)*200],axis=-1).astype('uint8')
        Image.fromarray(hsv,mode='HSV').convert('RGB').save(a.output/f'{dev}_direction_proxy.png')
        print(json.dumps(summary[-1]),flush=True)
    pd.DataFrame(summary).to_csv(a.output/'summary.csv',index=False)
    pd.DataFrame(review).to_csv(a.output/'review_form.csv',index=False)
    provenance=dict(node_source=str(a.nodes),pair_source=str(a.pairs),input_source=str(a.inputs),method='two-scale texture corridor evidence; does NOT assign anatomical myofibril identity',unchanged='existing Z objects and original geometric pair set; no model/mask modified',script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('myofibril_path_support.py'),Path(__file__).with_name('sarcgraph_texture.py')]})
    (a.output/'provenance.json').write_text(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
