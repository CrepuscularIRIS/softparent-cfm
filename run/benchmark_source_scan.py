"""Metadata-only strict survey shortlist, no model predictions or training reads."""
import json,concurrent.futures,requests
from pathlib import Path
from final_v231_prepare import exclusions,rows,P,O
from prepare_v23_fresh_gebco import group_bounds,exclusions as prior_groups
from audit_v23_global_tid import overlap
from audit_v23_noaa_catalog import URL,FIELDS
from catalog_v23_noaa_grids import scan
from train_gebco_unet_flow import save
OUT=Path('outputs/tgrs_benchmark_p0_v1/benchmark');OUT.mkdir(parents=True,exist_ok=True)
def setup():
 known,ext=prior_groups();gs=set(known)
 for p in [P/'partial_references.jsonl',P/'fresh_gebco/references.jsonl',P/'fresh_gebco_exact/references.jsonl',Path('data/gebco2026_reference_12k_v1/references.jsonl')]:
  gs.update(x['group_id'] for x in rows(p) if 'group_id' in x)
 ex=list(set(tuple(b) for b in exclusions()+list(ext)+[group_bounds(g) for g in gs]+[r['bounds'] for r in rows(Path('data/gebco2026_spatial_v2/references.jsonl')) if r['split']!='train']+[r['bbox'] for r in json.loads(Path('data/bathymetry_pilot_v0/summary.json').read_text())['sites']]+[r['bounds'] for r in json.loads((O/'FINAL_LOCK.json').read_text())['GEBCO']]))
 ex += [r['bounds'] for r in json.loads((O/'data/FINAL_CASES.json').read_text())['external']]+[r['bounds'] for r in json.loads((O/'data/EXTERNAL_STRICT_CASES.json').read_text())['cases']]
 used={a['survey'] for a in rows(P/'noaa_surveys/TRAIN_ONLY_SURVEY_LOCK.jsonl')}
 used.update(r['cruise'] for r in json.loads(Path('data/external_survey_v1/manifest.json').read_text())['cases'])
 used.update(r['survey'] for r in json.loads((O/'FINAL_LOCK.json').read_text())['external_priority'])
 used.update(r['survey'] for r in json.loads((O/'EXTERNAL_GEOGRAPHIC_ADDENDUM_LOCK.json').read_text())['candidates'])
 return ex,used
def main():
 ex,used=setup();save(OUT/'GEOGRAPHY_EXCLUSIONS.json',dict(bounds=ex,used_survey_ids=sorted(used),scope='all known whole GEBCO group cells + source windows + previous external footprints and pilot sites'))
 candidates=[];seen=set()
 for start,end in [(2018,2027),(2010,2018),(2000,2010),(1990,2000)]:
  if start==2018:d=json.loads((P/'noaa_products_metadata.json').read_text())
  else:
   try:
    r=requests.get(URL,params={'where':f'SURVEY_YEAR >= {start} AND SURVEY_YEAR < {end}','outFields':FIELDS,'returnGeometry':'true','outSR':4326,'f':'json','resultRecordCount':2000},timeout=100);r.raise_for_status();d=r.json();assert 'features' in d and not d.get('exceededTransferLimit');save(OUT/f'catalog_{start}_{end}.json',d)
   except Exception as e:print('catalog failure',start,repr(e),flush=True);continue
  ok=[]
  for f in d['features']:
   a=f['attributes'];n=a.get('SURVEY_NAME');xy=[v for ring in f.get('geometry',{}).get('rings',[]) for v in ring]
   if not n or n in used or n in seen or not xy or not a.get('DOWNLOAD_URL'):continue
   b=[min(v[0] for v in xy),min(v[1] for v in xy),max(v[0] for v in xy),max(v[1] for v in xy)]
   if b[2]-b[0]>180 or any(overlap(b,e) for e in ex):continue
   if any(x in n.upper() for x in ('NA179','NA180','AT50','JC149','FKT241011','KM1922','ILABSPARC')):continue
   seen.add(n);ok.append(dict(attributes=a,bounds=b,candidate_reason='strict metadata disjoint'))
  print('catalog',start,len(d['features']),'eligible',len(ok),flush=True);candidates.extend(ok)
 save(OUT/'CANDIDATES.json',dict(candidates=candidates,source=URL));print('candidate total',len(candidates),flush=True)
 # All geography-eligible catalog pages, no elevation or model scoring.
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  rr=list(pool.map(scan,candidates))
 save(OUT/'GRID_CATALOG.json',dict(candidates=rr))
 print('raster options',[(r['survey'],len(r['possible_raster_or_numeric_grids'])) for r in rr if r['possible_raster_or_numeric_grids']],flush=True)
if __name__=='__main__':main()
