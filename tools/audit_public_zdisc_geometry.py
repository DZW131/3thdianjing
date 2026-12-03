"""Inspect a bounded public segmentation slab; no paired raw images inferred."""
import argparse,io,json,hashlib
from pathlib import Path
import requests,numpy as np
from PIL import Image,ImageDraw
from audit_remote_heart_tiff import RangeFile

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if (a.output/'slab.npy').exists():p.error('Use a fresh output')
    a.output.mkdir(parents=True,exist_ok=True)
    meta=requests.get('https://api.figshare.com/v2/articles/31883983',timeout=30);meta.raise_for_status();m=meta.json()
    (a.output/'record.json').write_text(json.dumps(m,indent=2))
    file=next(f for f in m['files'] if f['name']=='seg_0.npy')
    f=RangeFile(file['download_url'],file['size'],24*1024*1024)
    header=f.fetch(0,128);stream=io.BytesIO(header)
    version=np.lib.format.read_magic(stream);shape,fortran,dtype=np.lib.format.read_array_header_1_0(stream)
    if version!=(1,0) or fortran or shape!=(1000,1000,100) or dtype!=np.dtype('<u2'):raise ValueError('Unexpected NPY header')
    offset=stream.tell();samples=[]
    for i in [64,192,320,448,576,704,832,960]:
        arr=np.frombuffer(f.fetch(offset+i*200000,200000),dtype=dtype).reshape(1000,100)
        samples.append(dict(axis0=i,positive=int((arr>0).sum()),values=np.unique(arr).tolist()))
    best=max(samples,key=lambda r:r['positive'])['axis0'];start=max(0,min(936,best-32))
    data=f.fetch(offset+start*200000,64*200000)
    slab=np.frombuffer(data,dtype=dtype).reshape(64,1000,100).copy();np.save(a.output/'slab.npy',slab)
    vals,counts=np.unique(slab,return_counts=True)
    palette=np.random.default_rng(0).integers(40,255,(65536,3),dtype=np.uint8);palette[0]=0
    projected=np.max(slab,axis=0)
    Image.fromarray(palette[projected]).resize((400,1000),Image.Resampling.NEAREST).save(a.output/'slab_projection_index_aspect.png')
    info=dict(file=file,header_shape=shape,dtype=str(dtype),array_order='C',slab_axis0_start=start,slab_shape=list(slab.shape),values={str(int(v)):int(c) for v,c in zip(vals,counts)},samples=samples,download_bytes=f.total,ranges=f.requests,slab_sha256=hashlib.sha256(slab.tobytes()).hexdigest(),notes='segmentation output for geometry/simulation; no matching raw image or weights in this record; pixel spacing and instance semantics require upstream confirmation; display is index-aspect, not calibrated geometry')
    (a.output/'audit.json').write_text(json.dumps(info,indent=2));print(json.dumps({k:v for k,v in info.items() if k not in ['ranges','file']}))

if __name__=='__main__':main()
