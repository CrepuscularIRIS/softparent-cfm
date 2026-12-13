"""Download public MGDS survey products via their research download form; preserve attribution."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,tarfile,gzip,shutil,json,hashlib,time
from datetime import datetime,timezone
ROOT=Path('data/external_survey_v1/raw')
SETS=[('NA179',33032,3677663,'NA179_Mariana1_150m_WGS84_srf.tif','10.60521/333032','2026-06-28','2026-07-21'),
      ('NA180',33048,3681148,'NA180_Mariana_2_100m_WGS84_srf.tif','10.60521/333048','2026-07-25','2026-08-16'),
      ('AT50-38',33116,3719102,'AT50-38_EM124_Bathymetry_25m.tif','10.60521/333116','2025-06','2025-07')]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def download(s):
    cruise,ds,uid,name,doi,start,end=s;path=ROOT/name;tar=ROOT/(cruise+'.tar')
    if not path.exists():
        for attempt in range(3):
            try:
                with requests.post('https://api.marine-geo.org/services/download/download_accept.php',
                     data=dict(purpose='Research',client='DataLink',force_download='1',data_uids=str(uid)),
                     stream=True,timeout=(25,120)) as r:
                    r.raise_for_status();assert 'tar' in r.headers.get('Content-Type','')
                    tmp=tar.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        for b in r.iter_content(1024*1024):f.write(b)
                    tmp.replace(tar)
                with tarfile.open(tar,'r:*') as a:
                    members=[m for m in a.getmembers() if m.isfile() and Path(m.name).name in (name,name+'.gz')]
                    assert len(members)==1,[(m.name,m.size) for m in a.getmembers()]
                    file=a.extractfile(members[0]);assert file
                    reader=gzip.GzipFile(fileobj=file) if members[0].name.endswith('.gz') else file
                    tmp=path.with_suffix('.tmp'); 
                    with tmp.open('wb') as f:shutil.copyfileobj(reader,f)
                    tmp.replace(path)
                break
            except Exception as e:
                if attempt==2:raise
                print('retry',cruise,repr(e),flush=True);time.sleep(3)
    r=dict(cruise=cruise,doi=doi,dataset_uid=ds,file_uid=uid,filename=name,size=path.stat().st_size,sha256=sha(path),
           source=f'https://www.marine-geo.org/tools/files/{ds}',license='CC BY 4.0',creator=('Ocean Exploration Trust (OET Data Manager)' if cruise.startswith('NA') else 'Brian Andrews; Ashton Flinders; Cathleen Yung; Michael Tepper-Rasmussen; Amanda Demopoulos'),
           acquisition_start=start,acquisition_end=end,expedition=(f'https://nautiluslive.org/cruise/{cruise.lower()}' if cruise.startswith('NA') else 'https://cmgds.marine.usgs.gov/fan_info.php?fan=2025-014-FA'),
           retrieved=datetime.now(timezone.utc).isoformat(),scope=('processed shipboard multibeam bathymetry; survey acquired after April 2026 GEBCO release' if cruise.startswith('NA') else 'processed shipboard multibeam bathymetry; published November 2026, acquired 2025; GEBCO source lineage not proven independent'))
    print(cruise,path.stat().st_size,flush=True);return r
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as e:r=list(e.map(download,SETS))
    (ROOT/'sources.json').write_text(json.dumps(r,indent=2)+'\n')
