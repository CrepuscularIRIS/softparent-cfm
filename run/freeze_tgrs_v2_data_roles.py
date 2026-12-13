"""Freeze metadata study roles before any v2 new elevation download or evaluation."""
import hashlib,json,re
from pathlib import Path
from scan_tgrs_v2_fresh_tid import overlap
D=Path('data/tgrs_v2_source_audit');O=Path('data/tgrs_v2_protocol');O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def group_bounds(g):
    m=re.search(r'_n([-\d.]+)_s([-\d.]+)_w([-\d.]+)_e([-\d.]+)_geotiff:(\d+):(\d+)$',g)
    assert m,g
    n,s,w,e=map(float,m.groups()[:4]);r,c=map(int,m.groups()[4:]);return [w+4*c,max(s,n-4*(r+1)),min(e,w+4*(c+1)),n-4*r]

def main():
    candidates=D/'fresh_geographic_candidates_extended.jsonl'
    all_rows=[json.loads(x) for x in candidates.open()];assert len(all_rows)==26
    # Frozen hash order, no target-value checks; preserve mutual spatial buffer.
    rows=[];dropped=[]
    for r in all_rows:
        if any(overlap(r['bounds'],a['bounds']) for a in rows):dropped.append(r['group_id'])
        else:rows.append(r)
    for i,r in enumerate(rows):r['role']='new_test_candidate' if i<18 else 'new_calibration_candidate'
    for i,a in enumerate(rows):
        for b in rows[i+1:]:assert not overlap(a['bounds'],b['bounds']),(a['group_id'],b['group_id'])
    old=[json.loads(x) for x in Path('data/gebco2026_spatial_v2/references.jsonl').open()]
    exclusions=[group_bounds(r['group_id']) for r in old if r['split']!='train']+[group_bounds(r['group_id']) for r in all_rows]
    exclusions.extend(r['bounds_wgs84'] for r in json.loads(Path('data/external_survey_v1/manifest.json').read_text())['cases'])
    exclusions.extend(s['bbox'] for s in json.loads(Path('data/bathymetry_pilot_v0/summary.json').read_text())['sites'])
    listed=json.loads((D/'mgds_file_listing.json').read_text())
    # Distinct survey groups assigned before any download; older source lineage is unknown.
    # New external tests are not yet a sealed verified set: these are whole-survey reservations.
    survey_roles={'FKt241011':'train_candidate','ILAB_SPARC':'train_candidate','KM1922_netcdf':'train_candidate','JC149':'new_external_test_candidate','Arquipelago_2003':'new_external_calibration_candidate'}
    records=[]
    for key,role in survey_roles.items():
        for row in listed[key]['rows']:
            t=row['text'];name=t.split(' Locale')[0].split(' Size')[0]
            m=re.search(r'Bounds West: ([-\d.]+) East: ([-\d.]+) South: ([-\d.]+) North: ([-\d.]+)',t)
            bounds=None
            if m and 'WGS84' in t:
                w,e,s,n=map(float,m.groups());w=w-360 if w>180 else w;e=e-360 if e>180 else e;bounds=[w,s,e,n]
            if role=='train_candidate' and bounds is None:eligible=False;reason='unverified WGS84 bounds'
            elif role=='train_candidate' and any(overlap(bounds,b) for b in exclusions):eligible=False;reason='metadata footprint intersects excluded previous or reserved geographic group; do not acquire whole file'
            elif role=='train_candidate' and str(row['file_uid'])=='3561291':eligible=False;reason='duplicated San Antonio Canyon extent, use one source product only'
            else:eligible=role=='train_candidate';reason='metadata eligibility only' if eligible else 'reserved whole survey; not downloaded/opened'
            records.append(dict(survey=key,role=role,file_uid=row['file_uid'],name=name,bounds_wgs84=bounds,eligible_train_download=eligible,reason=reason))
    doc=dict(status='frozen candidate roles metadata only; final quality/count and source-lineage audit pending',new_gebco_candidates=rows,excluded_mutual_buffer_candidates=dropped,survey_roles=survey_roles,survey_files=records,excluded_old_and_new_group_bounds=exclusions,source_hashes={'gebco_candidates':sha(candidates),'mgds_listing':sha(D/'mgds_file_listing.json')},rule='Old test/calibration/dev and previously viewed survey footprints excluded from training; v2 new candidate roles never opened for training; new external test candidate requires final provenance/coverage check; no use of V1 test or old external for final score.')
    path=O/'CANDIDATE_LOCK.json';encoded=json.dumps(doc,indent=2,ensure_ascii=False)+'\n'
    if path.exists():assert path.read_text()==encoded
    else:path.write_text(encoded)
    print('GEBCO reserved',len(rows),'survey metadata:')
    for r in records:print(r['survey'],r['file_uid'],r['eligible_train_download'],r['reason'])
if __name__=='__main__':main()
