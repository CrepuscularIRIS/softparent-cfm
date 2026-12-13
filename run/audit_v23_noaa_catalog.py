"""Metadata-only NOAA multibeam product catalog and spatial eligibility screening."""
import json,re,requests
from collections import Counter
from pathlib import Path
from audit_v23_global_tid import ROOT,overlap,sha,rows
from prepare_v23_fresh_gebco import exclusions
URL='https://services2.arcgis.com/C8EMgrsFcRFL6LrL/ArcGIS/rest/services/Multibeam_Bathymetry_Datasets/FeatureServer/3/query'
FIELDS='DATASET_NAME,DATASET_ID,SURVEY_NAME,SURVEY_ID,NGDC_ID,PLATFORM,SOURCE,PROJECT_NAME,START_DATE,END_DATE,SURVEY_YEAR,DOWNLOAD_URL,FILE_COUNT'

def main():
    r=requests.get(URL,params={'where':'SURVEY_YEAR >= 2018','outFields':FIELDS,'returnGeometry':'true','outSR':4326,'f':'json','resultRecordCount':2000},timeout=60);r.raise_for_status();d=r.json();assert 'features' in d and not d.get('exceededTransferLimit')
    raw=ROOT/'noaa_products_metadata.json';raw.write_text(json.dumps(d,indent=2)+'\n');_,ex=exclusions();out=[];count=Counter()
    for f in d['features']:
        a=f['attributes'];name=' '.join(str(a.get(k) or '') for k in ('SURVEY_NAME','DATASET_NAME','NGDC_ID')).upper();g=f.get('geometry',{});coords=[xy for ring in g.get('rings',[]) for xy in ring]
        if not coords:reason='no footprint';b=None
        else:
            b=[min(x[0] for x in coords),min(x[1] for x in coords),max(x[0] for x in coords),max(x[1] for x in coords)]
            if any(x in name for x in ('NA180','NA179','AT50-38','AT50_38','JC149','ARQUIPELAGO','FKT241011','ILABSPARC','ILAB-SPARC','KM1922')):reason='excluded reserved/known survey'
            elif b[2]-b[0]>180:reason='dateline ambiguous bbox'
            elif any(overlap(b,x) for x in ex):reason='buffer intersects held/known external geography'
            elif not a.get('DOWNLOAD_URL'):reason='no source URL'
            else:reason='metadata eligible, resolution and source lineage unverified'
        count[reason]+=1;out.append(dict(attributes=a,bounds=b,candidate_reason=reason))
    cand=[a for a in out if a['candidate_reason'].startswith('metadata eligible')];surveys={a['attributes']['SURVEY_ID'] for a in cand if a['attributes']['SURVEY_ID'] is not None}
    p=ROOT/'noaa_product_candidates.jsonl';p.write_text(''.join(json.dumps(x)+'\n' for x in out));report=dict(source=URL,query_scope='survey_year>=2018; multibeam products polygons; catalogue only, not elevation',records=len(out),candidate_records=len(cand),distinct_candidate_survey_ids=len(surveys),counts=dict(count),native_spacing_verified=0,admitted_crops=0,metadata_sha256=sha(raw),candidate_sha256=sha(p),warning='A product polygon is not proof of a native 25–100 m raster or complete measured support. No candidate treated as admitted data. No reserved survey data read.')
    (ROOT/'noaa_catalog_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
if __name__=='__main__':main()
