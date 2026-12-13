"""Read only public catalogue pages of geographically eligible survey candidates."""
import concurrent.futures,json,re
from urllib.parse import urljoin,urlparse,unquote
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from audit_v23_global_tid import ROOT,rows,sha

def scan(r):
    a=r['attributes'];url=a['DOWNLOAD_URL'];p={'survey':a['SURVEY_NAME'],'survey_id':a['SURVEY_ID'],'metadata_url':url,'bounds':r['bounds']}
    try:
        resp=requests.get(url,timeout=20);resp.raise_for_status();s=BeautifulSoup(resp.text,'html.parser');links={}
        for link in s.find_all('a',href=True):
            u=urljoin(resp.url,link['href']);name=unquote(urlparse(u).path.split('/')[-1]);l=name.lower()
            if not re.search(r'\.(?:tiff?|grd|bag|nc|asc|xyz)(?:\.gz)?$',l):continue
            if any(x in l for x in ('backscatter','bscat','shade','hillshade','image','overlay','uncertainty','slope')):continue
            m=re.search(r'(?:^|[_-])(25|30|40|50|60|75|80|90|100)(?:\s*)m(?:[_\-.]|$)',l)
            links[u]={'url':u.replace('http://','https://',1),'name':name,'filename_m_spacing_claim':int(m.group(1)) if m else None}
        return dict(**p,status='catalog only',possible_raster_or_numeric_grids=list(links.values()))
    except Exception as e:return dict(**p,status='metadata_fetch_failed',error=repr(e),possible_raster_or_numeric_grids=[])
def main():
    rs=[r for r in rows(ROOT/'noaa_product_candidates.jsonl') if r['candidate_reason'].startswith('metadata eligible')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:result=list(pool.map(scan,rs))
    p=ROOT/'noaa_grid_file_candidates.jsonl';p.write_text(''.join(json.dumps(r)+'\n' for r in result));with_grid=[r for r in result if r['possible_raster_or_numeric_grids']];with_spacing=[r for r in with_grid if any(x['filename_m_spacing_claim'] is not None for x in r['possible_raster_or_numeric_grids'])]
    a=dict(scope='catalog only; no raster downloaded or sampled',candidate_survey_pages=len(result),pages_accessible=sum(r['status']=='catalog only' for r in result),surveys_with_possible_numeric_grid_links=len(with_grid),surveys_with_25_100m_filename_hint=len(with_spacing),grid_like_links=sum(len(r['possible_raster_or_numeric_grids']) for r in result),filename_hint_links=sum(sum(x['filename_m_spacing_claim'] is not None for x in r['possible_raster_or_numeric_grids']) for r in result),native_grid_verified=0,admitted_samples=0,manifest_sha256=sha(p),warning='Filename hints are not raster registration, resolution, quality, survey lineage, or even proof of elevation.')
    (ROOT/'noaa_grid_file_audit.json').write_text(json.dumps(a,indent=2)+'\n');print(a,flush=True)
if __name__=='__main__':main()
