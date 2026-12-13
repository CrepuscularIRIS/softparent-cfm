"""Registered native ETOPO5 nodes for each GEBCO centre crop, with reusable provenance."""
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.nn import functional as F

from data_module.manifest import sha256_file

BANK = Path('data/gebco2026_reference_12k_v1')
SPATIAL = Path('data/gebco2026_spatial_v2')
SOURCE = Path('data/raw/etopo5_global/ETOPO5.DAT')
PAIRS = Path('data/etopo5_gebco_pairs_v1')


def coarse_field(nodes, offset):
    pos = torch.arange(256, device=nodes.device) / 20
    x = (offset[:,0,None] + pos) * (2/15) - 1
    y = (offset[:,1,None] + pos) * (2/15) - 1
    grid = torch.stack(torch.broadcast_tensors(x[:,None,:], y[:,:,None]), dim=-1)
    return F.grid_sample(nodes[:,None].float(), grid, align_corners=True, padding_mode='border')


def prepare():
    PAIRS.mkdir(exist_ok=False)
    grid = np.memmap(SOURCE, dtype='>i2', mode='r', shape=(2160,4320))
    audit = {'etopo5_sha256':sha256_file(SOURCE),'sets':{}}
    source_audit=json.loads(Path('outputs/oceanic_source_audit_v1/audit.json').read_text())
    assert audit['etopo5_sha256']==source_audit['etopo5_sha256']
    groups = {}
    for split,root in [('train',BANK),('dev',SPATIAL)]:
        manifest=root/'references.jsonl'
        rows=[r for line in manifest.open() if (r:=json.loads(line))['split']==split]
        nodes=[]; offsets=[]; ids=[]; differences=[]
        groups[split]={r['group_id'] for r in rows}
        for i,r in enumerate(rows):
            west,south,east,north=r['bounds']
            px=(east-west)/512
            py=(north-south)/512
            assert abs(px-1/240)<1e-8 and abs(py-1/240)<1e-8
            x=((west+128.5*px)%360)*12
            y=(90-north+128.5*py)*12
            ix,iy=int(np.floor(x)),int(np.floor(y))
            assert 0<=iy<=2160-16
            tile=grid[iy:iy+16,(ix+np.arange(16))%4320].astype(np.int16)
            nodes.append(tile);offsets.append([x-ix,y-iy]);ids.append(r['id'])
            if split=='train':
                assert r['index']==i
            else:
                with rasterio.open(root/r['files']['elevation']['path']) as d:
                    z=d.read(1)[128:384,128:384]
                    assert np.allclose(d.xy(128,128),(west+128.5*px,north-128.5*py))
                with rasterio.open(root/r['files']['quality']['path']) as d:
                    q=d.read(1)[128:384,128:384].astype(bool)
                c=coarse_field(torch.tensor(tile[None]),torch.tensor([offsets[-1]]))[0,0].numpy()
                differences.append(float(np.sqrt(np.mean((z[q]-c[q])**2))))
        np.savez(PAIRS/(split+'.npz'),nodes=np.stack(nodes),offset=np.array(offsets,np.float32),ids=ids)
        audit['sets'][split]=dict(n=len(rows),groups=len(groups[split]),manifest_sha256=sha256_file(manifest),pair_sha256=sha256_file(PAIRS/(split+'.npz')))
        if differences:
            audit['dev_difference_m']=np.mean(differences)
            assert abs(audit['dev_difference_m']-source_audit['cross_product_rmse_group_mean_m'])<.01
    assert not groups['dev'] & groups['train']
    assert (len(groups['train']),len(groups['dev']),len(nodes))==(119,22,22)
    assert audit['sets']['train']['n']==12480
    (PAIRS/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')


if __name__=='__main__':
    prepare()
