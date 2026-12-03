"""Texture-based path support between existing Z nodes, not anatomical bundle IDs."""
import numpy as np
from scipy.ndimage import map_coordinates

def longest_gap(valid):
    best=run=0
    for value in valid:
        run=0 if value else run+1;best=max(best,run)
    return best/max(1,len(valid))

def path_support(start,end,fields,width=6):
    start=np.asarray(start,float);end=np.asarray(end,float);delta=end-start
    length=float(np.linalg.norm(delta))
    if length<1e-6:raise ValueError('Coincident endpoints')
    along=delta/length;normal=np.array([-along[1],along[0]])
    # Endpoint margins permit the Z-line itself to lie outside the texture-supported region.
    t=np.linspace(.12,.88,max(16,min(256,int(length))))
    offsets=np.linspace(-width,width,5)
    points=start[:,None,None]+delta[:,None,None]*t[None,:,None]+normal[:,None,None]*offsets[None,None,:]
    coords=points.reshape(2,-1)
    stats=[]
    for coherence,vr,vc in fields:
        co=map_coordinates(coherence,coords,order=1,mode='constant',cval=0).reshape(len(t),5)
        alignment=(map_coordinates(vr*vr,coords,order=1,mode='constant')*along[0]**2+2*map_coordinates(vr*vc,coords,order=1,mode='constant')*along[0]*along[1]+map_coordinates(vc*vc,coords,order=1,mode='constant')*along[1]**2).reshape(len(t),5)
        confident=co>=.2
        supported=confident&(alignment>=.65)
        opposed=confident&(alignment<=.35)
        # Require agreement from the majority of samples across each corridor section.
        section_supported=supported.sum(1)>=3
        stats.append(dict(coverage=float(section_supported.mean()),gap=longest_gap(section_supported),conflict=float((opposed.sum(1)>=3).mean()),confidence=float(confident.mean())))
    support=all(s['coverage']>=.6 and s['gap']<=.25 for s in stats)
    conflict=all(s['conflict']>=.5 for s in stats)
    return dict(path_status='supported_proxy' if support else 'direction_conflict_proxy' if conflict else 'uncertain_proxy',path_coverage=float(np.mean([s['coverage'] for s in stats])),path_max_gap=float(max(s['gap'] for s in stats)),path_conflict=float(np.mean([s['conflict'] for s in stats])))
