"""DeepLab whole-image inference with optional legacy mitochondrial postprocessing."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(variable,'1')

import numpy as np
from PIL import Image
from scipy import ndimage
import torch


PALETTE=np.array([[0,0,0],[255,60,60],[255,190,25],[30,235,160],[205,110,255]],dtype=np.uint8)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def overlay(image,mask):
    if image.shape[:2]!=mask.shape or not np.isin(mask,[0,1,2,3,4]).all():raise ValueError('invalid mask')
    edge=np.zeros(mask.shape,dtype=bool)
    edge[1:]|=(mask[1:]>0)&(mask[1:]!=mask[:-1]);edge[:-1]|=(mask[:-1]>0)&(mask[:-1]!=mask[1:])
    edge[:,1:]|=(mask[:,1:]>0)&(mask[:,1:]!=mask[:,:-1]);edge[:,:-1]|=(mask[:,:-1]>0)&(mask[:,:-1]!=mask[:,1:])
    edge[0]|=mask[0]>0;edge[-1]|=mask[-1]>0;edge[:,0]|=mask[:,0]>0;edge[:,-1]|=mask[:,-1]>0
    edge=ndimage.binary_dilation(edge,iterations=1)&(mask>0)
    result=image.copy();result[edge]=PALETTE[mask[edge]]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('project','checkpoint','classifier','input','output'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--limit',type=int)
    p.add_argument('--shard-count',type=int,default=1);p.add_argument('--shard-index',type=int,default=0)
    a=p.parse_args()
    if a.output.exists():p.error('output must be new')
    model_hash=digest(a.checkpoint);rf_hash=digest(a.classifier)
    if model_hash!='cc0adf15f3051aa13413224b57da6c09c3d4a8adf314112d3005e5337b536e2d':raise ValueError('unexpected checkpoint')
    if rf_hash!='e34eb63a07351192f9018a533dea3b2782b5117adca53b3cf42ec58e40fd4593':raise ValueError('unexpected RF classifier')
    with (a.input/'samples.csv').open(encoding='utf-8-sig',newline='') as f:samples=list(csv.DictReader(f))
    if len({r['sample_id'] for r in samples})!=len(samples):raise ValueError('duplicate input')
    if a.shard_count<1 or not 0<=a.shard_index<a.shard_count:raise ValueError('invalid shard')
    samples=samples[a.shard_index::a.shard_count]
    if not samples:raise ValueError('empty shard')
    if a.limit:samples=samples[:a.limit]
    sys.path.insert(0,str(a.project))
    from modeling.backbone import resnet
    resnet.ResNet._load_pretrained_model=lambda self:None
    from modeling.deeplab import DeepLab
    from utils.jijie.inference import predict_logits
    from utils.jijie.postprocess import postprocess_mito_mask
    torch.set_num_threads(2)
    if a.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    net=DeepLab(backbone='resnet',output_stride=16,num_classes=5,sync_bn=False).to(a.device).eval()
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in ckpt.get('state_dict',ckpt).items()},strict=True)
    a.output.mkdir(parents=True)
    for folder in ('raw_masks','post_masks','raw_overlays','post_overlays','post_colors'):(a.output/folder).mkdir()
    rows=[]
    with torch.inference_mode():
      for i,r in enumerate(samples):
        sid=r['sample_id'];path=a.input/'JPEGImages'/(sid+'.jpg')
        if digest(path)!=r['jpeg_sha256']:raise ValueError('input JPEG hash mismatch: '+sid)
        image=Image.open(path).convert('RGB');arr=np.asarray(image);gray=np.asarray(image.convert('L'))
        if image.size!=(int(r['width']),int(r['height'])):raise ValueError('input shape mismatch')
        x=(arr.astype('float32')/255-np.array([.485,.456,.406],dtype='float32'))/np.array([.229,.224,.225],dtype='float32')
        x=torch.from_numpy(x.transpose(2,0,1).copy())[None].to(a.device)
        raw=predict_logits(net,x,5,inference_mode='sliding',window_size=640,stride=320).argmax(1)[0].cpu().numpy().astype('uint8')
        post,stats=postprocess_mito_mask(raw.astype('int32'),gray_image=gray,classifier_path=str(a.classifier),use_texture_refine=True)
        post=post.astype('uint8')
        if post.shape!=raw.shape or not np.isin(post,[0,1,2,3,4]).all():raise ValueError('invalid postprocessed output')
        Image.fromarray(raw).save(a.output/'raw_masks'/(sid+'.png'))
        Image.fromarray(post).save(a.output/'post_masks'/(sid+'.png'))
        Image.fromarray(PALETTE[post]).save(a.output/'post_colors'/(sid+'.png'))
        Image.fromarray(overlay(arr,raw)).save(a.output/'raw_overlays'/(sid+'.jpg'),quality=95,subsampling=0)
        Image.fromarray(overlay(arr,post)).save(a.output/'post_overlays'/(sid+'.jpg'),quality=95,subsampling=0)
        rows.append(dict(sample_id=sid,source_tif=r['source_tif'],tif_sha256=r['tif_sha256'],jpeg_sha256=r['jpeg_sha256'],
                         width=image.width,height=image.height,unified_count=stats['unified_count'],refined_count=stats['refined_count']))
        if (i+1)%10==0 or i+1==len(samples):print(f'{i+1}/{len(samples)}',flush=True)
        del x,raw,post
    with (a.output/'manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    meta=dict(complete=True,images=len(rows),checkpoint_sha256=model_hash,rf_sha256=rf_hash,
        method='DeepLabV3+ ResNet, whole image sliding window 640 stride 320; legacy component class unification + RF texture refinement',
        shard_count=a.shard_count,shard_index=a.shard_index,
        class_ids={'0':'background','1':'severe','2':'moderate','3':'healthy','4':'autophagy'},
        colors=PALETTE.tolist(),
        caveats=['semantic prediction, not instance-separated segmentation',
                 'adjacent same-class mitochondria may merge; no instance count claim',
                 'new dataset lacks exhaustive annotations; no accuracy claim',
                 'all predictions require clinician review; not clinical diagnosis',
                 'JPEG inference source derived from first TIFF frame; input and original TIFF hashes recorded'])
    (a.output/'provenance.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':main()
