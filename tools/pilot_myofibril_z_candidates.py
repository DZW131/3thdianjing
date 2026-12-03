"""Exploratory dark-band candidates inside published myofibril masks, NOT Z-disc GT."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image,ImageDraw,ImageSequence

def candidates(image,mask,short,long):
    if image.shape!=mask.shape or short<1 or long<=short:raise ValueError('Invalid shape/window')
    mask=ndi.binary_erosion(mask,iterations=2)
    if not mask.any():return np.zeros(mask.shape,bool)
    # Unlike MATLAB's column-wise fillmissing, this uses nearest valid pixels in 2D.
    idx=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True)
    filled=image.astype('float32')[tuple(idx)]
    filled=ndi.median_filter(filled,size=3)
    fine=ndi.uniform_filter1d(filled,short,axis=1,mode='nearest')
    coarse=ndi.uniform_filter1d(filled,long,axis=1,mode='nearest')
    result=(fine<coarse*.98)&mask
    lab,n=ndi.label(result);counts=np.bincount(lab.ravel());keep=counts>=6;keep[0]=False
    return keep[lab]

def read_stack(path):
    with Image.open(path) as im:return np.stack([np.array(s.copy()) for s in ImageSequence.Iterator(im)])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a fresh output')
    a.output.mkdir(parents=True)
    raw=read_stack(a.data/'raw.tif');m=read_stack(a.data/'cell1-myofibrils-substack.tif')
    if raw.shape[0]!=m.shape[0] or m.shape[1:]!=(raw.shape[1]*2,raw.shape[2]*2):raise ValueError('Unexpected pairing')
    masks=np.stack([np.array(Image.fromarray(x).resize((raw.shape[2],raw.shape[1]),Image.Resampling.NEAREST))>0 for x in m])
    rows=[];panels=[]
    lo,hi=np.percentile(raw,[1,99]);display=np.clip((raw.astype(float)-lo)*255/max(hi-lo,1),0,255).astype('uint8')
    for short,long in [(10,25),(20,50),(40,100)]:
        tag=f'w{short}_{long}';folder=a.output/tag;folder.mkdir()
        for i in range(len(raw)):
            c=candidates(raw[i],masks[i],short,long)
            Image.fromarray(c.astype('uint8')*255).save(folder/f'slice_{i:02d}_candidate.png')
            lab,n=ndi.label(c)
            rows.append(dict(condition=tag,slice=i,candidate_components=n,candidate_pixels=int(c.sum()),myofibril_pixels=int(masks[i].sum()),fraction_in_myofibrils=float(c.sum()/max(1,masks[i].sum()))))
            if i==len(raw)//2:
                rgb=np.repeat(display[i,...,None],3,axis=2);rgb[c]=(rgb[c]*.4+np.array([255,50,20])*.6).astype('uint8')
                # Fixed common field for comparison. Preserve source pixels in saved masks.
                cut=Image.fromarray(rgb).crop((500,50,1524,434))
                canvas=Image.new('RGB',(1024,420),'white');canvas.paste(cut,(0,36));ImageDraw.Draw(canvas).text((8,8),f'{tag}: dark-band hypotheses only; NOT verified Z-discs',fill='black');canvas.save(a.output/(tag+'_preview.png'));panels.append(canvas)
    sheet=Image.new('RGB',(1024,420*3),'white')
    for i,im in enumerate(panels):sheet.paste(im,(0,i*420))
    sheet.save(a.output/'window_comparison.png')
    with (a.output/'candidate_statistics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary=dict(count=len(raw),conditions=3,source='CellSMB published segmentation outputs, not manual GT',mask_resampling='nearest neighbor 2x XY reduction',method='local intensity ratio .98, 2px mask erosion, remove <6px components; exploratory adaptation, NOT exact MATLAB reproduction',scope='no trained model, no ground truth metric, no sarcomere pairing or alpha angles',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.output/'provenance.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))

if __name__=='__main__':main()
