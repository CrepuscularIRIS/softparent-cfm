"""Score saved generated heights after generation; no network weights or holdouts read."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion,gaussian_filter,map_coordinates

from oceanic_dual_grid_diagnostic import profiles


def native_difference(h,q,nodes,offset):
    rows,cols=np.indices(nodes.shape)
    y=(rows-offset[1])*20
    x=(cols-offset[0])*20
    eligible=(x>=0)&(x<255)&(y>=0)&(y<255)
    valid=map_coordinates(q.astype(float),[y,x],order=1,mode='constant')>.999999
    v=map_coordinates(h.astype(float),[y,x],order=1,mode='constant')
    err=(v-nodes)[eligible&valid]
    return float(np.sqrt(np.mean(err**2))) if len(err) else None


def metrics(h,z,q,m,dx,dy,lanes,flat):
    support=q&~m
    err=(h-z)[support].astype(float)
    row=dict(rmse_m=float(np.sqrt((err**2).mean())),
             fine_max_m=float(np.abs((h-z)[m]).max()) if m.any() else None)
    for sigma,radius,suffix in [(0,1,'native'),(2,9,'smoothed')]:
        geom=support&binary_erosion(q,iterations=radius)
        if not geom.any():continue
        def slopes(a):
            a=a.astype(float)
            gy,gx=np.gradient(gaussian_filter(a,sigma) if sigma else a,dy,dx)
            return np.stack((-gx[geom],-gy[geom],np.ones(geom.sum())),axis=1)
        n,nr=slopes(h),slopes(z)
        slope=lambda v:np.degrees(np.arctan(np.linalg.norm(v[:,:2],axis=1)))
        normalize=lambda v:v/np.linalg.norm(v,axis=1,keepdims=True)
        row['slope_'+suffix+'_deg']=float(np.abs(slope(n)-slope(nr)).mean())
        row['normal_'+suffix+'_deg']=float(np.degrees(np.arccos(np.clip((normalize(n)*normalize(nr)).sum(axis=1),-1,1))).mean())
    near=support & binary_erosion(q,iterations=9)
    if flat and near.any():
        def roughness(a):
            return np.sqrt(np.mean((a-gaussian_filter(a,2))[near]**2))
        row['flat_roughness_excess_m']=float(roughness(h)-roughness(z))
    offsets=[];ratios=[]
    for p in lanes:
        a,b=p['a'],p['b']
        v=h[p['line'],a:b+1].astype(float)
        diff=p['sign']*(v-np.linspace(p['left_shoulder_m'],p['right_shoulder_m'],len(v)))
        j=1+int(np.argmax(diff[1:-1]))
        offsets.append(abs(a+j-p['peak'])*p['spacing_m'])
        ratios.append(diff[j]/p['relief_m'])
    if offsets:
        row['peak_offset_m']=float(np.mean(offsets))
        row['peak_retained_ratio']=float(np.mean(ratios))
        row['peak_relative_amplitude_error']=float(np.mean(np.abs(np.array(ratios)-1)))
    return row


def verify(path):
    table=defaultdict(list)
    assert (path/'generation.json').is_file()
    for p in sorted((path/'predictions').glob('*.npz')):
        rid,name=p.stem.split('_',1)
        with np.load(p) as d:
            z,q,m,dx,dy=(d[k] for k in ('reference','quality','mask','dx','dy'))
            gap=np.zeros_like(q);gap[:,80:176]=True
            lanes=profiles(z,q,gap,1,dx) if name in ('band','VF') else []
            for key in ('coarse','base','draw','mean4','reference'):
                if key=='coarse' and name=='VF':continue
                h=d[key]
                a=metrics(h,z,q,m,dx,dy,lanes,bool(d['flat']))
                if name!='VF':
                    a['etopo_native_node_disagreement_m']=native_difference(h,q,d['nodes'],d['offset'])
                if key in ('draw','mean4','base') and m.any():
                    assert a['fine_max_m']==0.
                table[name,key].append(dict(id=rid,**a))
    summary={}
    for (name,key),rows in table.items():
        assert len(rows)==len({r['id'] for r in rows})==22
        group=summary.setdefault(name,{})
        group[key]={k:float(np.mean(v)) for k in set.union(*(set(r) for r in rows))-{'id'}
                    if (v:=[r[k] for r in rows if r.get(k) is not None])}
    paired={}
    for name in summary:
        diffs=[v['rmse_m']-b['rmse_m'] for v,b in zip(table[name,'mean4'],table[name,'base'],strict=True) if v['id']==b['id']]
        assert len(diffs)==22
        boot=np.random.default_rng(1127).choice(diffs,size=(5000,22),replace=True).mean(axis=1)
        paired[name]=dict(mean4_minus_base_m=float(np.mean(diffs)),ci95=np.quantile(boot,[.025,.975]).tolist(),improved_groups=sum(x<0 for x in diffs))
    (path/'verifier_cases.jsonl').write_text(''.join(json.dumps(dict(case=n,method=k,**r))+'\n' for (n,k),rs in table.items() for r in rs))
    (path/'verifier.json').write_text(json.dumps(dict(groups=22,summary=summary,paired=paired),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);verify(p.parse_args().path)
