"""Independent array/provenance/holdout verification for the partial NOAA bank."""
import hashlib,json,math
from collections import Counter
from pathlib import Path
import numpy as np,rasterio
from rasterio.windows import Window
from audit_v23_global_tid import ROOT,rows,sha,overlap
from prepare_v23_fresh_gebco import exclusions
from finalize_v23_data_gate import area_overlap
BANK=ROOT/'noaa_surveys'
def main():
    _,ex=exclusions();sources=rows(BANK/'source_receipts.jsonl');byid={r['survey_id']:r for r in sources};accepted=[];per=Counter();explicit_vert=set();unit_unknown=set();old=[]
    for p in ('references.jsonl','references128.jsonl'):old.extend(rows(Path('data/tgrs_v2_training_surveys')/p))
    old_b=[r['bounds'] for r in old];src_hashes={};old_overlaps=[];strict_both=0
    for s in (128,256):
        refs=rows(BANK/f'references{s}.jsonl');z=np.load(BANK/f'z{s}.npy',mmap_mode='r');sp=np.load(BANK/f'spacing{s}.npy',mmap_mode='r');assert len(refs)==len(z)==len(sp);last=None;ds=None
        for i,r in enumerate(refs):
            src=byid[r['survey_id']];assert src['status']=='native_metadata_verified' and src['native_sha256']==r['source_sha256']
            if last!=r['source_path']:
                if ds:ds.close()
                ds=rasterio.open(r['source_path']);last=r['source_path'];src_hashes[last]=sha(Path(last));assert src_hashes[last]==r['source_sha256'] and ds.crs is not None
                assert not any(overlap(src['native_bounds'],b) for b in ex)
            a=ds.read(1,window=Window(r['col'],r['row'],s,s),masked=True);v=np.asarray(a.data,np.float32);assert not np.ma.getmaskarray(a).any() and np.isfinite(v).all() and v.min()>=-12000 and v.max()<0
            assert np.array_equal(z[i],v) and np.allclose(sp[i],[r['dx_m'],r['dy_m']],rtol=1e-6) and hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()==r['center_pixel_sha256']
            assert not any(overlap(r['bounds'],b) for b in ex);assert 25<=max(r['dx_m'],r['dy_m'])<=100
            strict_both+=int(25<=min(r['dx_m'],r['dy_m']));per[r['survey_id']]+=1
            if 'VERT_CS' in src['crs'] or str(src.get('unit')).lower() in ('m','metre','meter'):explicit_vert.add(r['survey_id'])
            else:unit_unknown.add(r['survey_id'])
            area=(r['bounds'][2]-r['bounds'][0])*(r['bounds'][3]-r['bounds'][1]);
            if any(area_overlap(r['bounds'],b)>.25*min(area,(b[2]-b[0])*(b[3]-b[1])) for b in old_b):old_overlaps.append(r['center_pixel_sha256'])
            accepted.append(r)
        if ds:ds.close()
    assert len({r['center_pixel_sha256'] for r in accepted})==len(accepted)
    assert len({r['source_sha256'] for r in accepted})==len(per), 'two admitted surveys share identical source raster'
    # For the same native file, verify crop pixel footprints are disjoint even between 128 and 256.
    for i,a in enumerate(accepted):
        for b in accepted[:i]:
            if a['survey_id']==b['survey_id']:
                x,y=a['col'],a['row'];X,Y=b['col'],b['row'];assert x+a['size']<=X or X+b['size']<=x or y+a['size']<=Y or Y+b['size']<=y
            else:
                aa=(a['bounds'][2]-a['bounds'][0])*(a['bounds'][3]-a['bounds'][1]);bb=(b['bounds'][2]-b['bounds'][0])*(b['bounds'][3]-b['bounds'][1]);assert area_overlap(a['bounds'],b['bounds'])<=.25*min(aa,bb)+1e-12
    result=dict(status='spatial and numerical audit passed for partial bank; vertical-datum metadata incomplete; NOT approved for full v2.3',candidate_windows=len(accepted),provenance_distinct_surveys=len(per),strict_both_axis_25_100_windows=strict_both,max_axis_25_100_windows=len(accepted),old_survey_window_overlap_gt25_count=len(old_overlaps),old_survey_window_overlap_hashes=old_overlaps,source_vertical_crs_or_band_unit_explicit_surveys=len(explicit_vert),source_vertical_crs_or_band_unit_unspecified_surveys=len(unit_unknown),explicit_vertical_metadata_window_count=sum(per[x] for x in explicit_vert),old_survey_crop_count=len(old),new_source_sha256_verified=src_hashes,source_read_scope='only selected train-side candidate grids: actual conflicting raster bbox rejected before band read',no_sealed_raster_opened=True,arrays_sha256={p.name:sha(p) for p in BANK.glob('*.npy')},source_receipts_sha256=sha(BANK/'source_receipts.jsonl'),note='NOAA processed gridded bathymetry, not raw soundings; source-level vertical datum/unit missing for many TIFFs, do not equate their numeric admission with complete geodetic acceptance')
    (BANK/'independent_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='new_source_sha256_verified'},indent=2),flush=True)
if __name__=='__main__':main()
