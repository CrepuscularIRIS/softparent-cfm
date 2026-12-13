"""Train-only 512 outer windows at /2 native spacing; exact area avg and all-TID support."""
import json,hashlib
from pathlib import Path
import numpy as np
BANK=Path('data/gebco2026_reference_12k_v1');OUT=Path('data/tgrs_v21_outer_context');OUT.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
rows=[json.loads(x) for x in (BANK/'references.jsonl').open()];assert len(rows)==12480 and all(r['split']=='train' and r['index']==i for i,r in enumerate(rows))
z0=np.load(BANK/'elevation_m.npy',mmap_mode='r');q0=np.load(BANK/'quality_tid11.npy',mmap_mode='r');groups={}
for i,r in enumerate(rows):groups.setdefault(r['group_npz'],[]).append((i,r))
z=np.lib.format.open_memmap(OUT/'z2.npy',mode='w+',dtype=np.float32,shape=(len(rows),256,256));q=np.lib.format.open_memmap(OUT/'q2.npy',mode='w+',dtype=np.bool_,shape=z.shape)
for j,(name,rs) in enumerate(groups.items()):
 with np.load(BANK/'source_groups'/name,allow_pickle=False) as a:
  zz,qq=a['z'],a['q']
  for i,r in rs:
   y,x=r['local_r'],r['local_c'];v=zz[y-256:y+256,x-256:x+256];k=qq[y-256:y+256,x-256:x+256];assert v.shape==(512,512) and np.array_equal(v[128:384,128:384],z0[i]) and np.array_equal(k[128:384,128:384],q0[i]);z[i]=v.reshape(256,2,256,2).mean((1,3));q[i]=k.reshape(256,2,256,2).all((1,3))
 if j%20==0:print(j,len(groups),flush=True)
z.flush();q.flush();del z,q
(OUT/'audit.json').write_text(json.dumps(dict(n=len(rows),groups=len(groups),scope='train-only 512 footprint /2; exact center identity verified; no holdout values',bank_manifest_sha256=sha(BANK/'references.jsonl'),files={x:sha(OUT/x) for x in ('z2.npy','q2.npy')}),indent=2)+'\n')
