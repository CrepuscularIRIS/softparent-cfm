"""Verify actual train-only partial expansion and issue fail-closed data admission gate."""
import json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_v23_global_tid import ROOT,rows,sha,overlap
from prepare_v23_fresh_gebco import exclusions,EXISTING,ROLE

def cb(b):
    x,y,X,Y=b;return [(3*x+X)/4,(3*y+Y)/4,(x+3*X)/4,(y+3*Y)/4]
def area_overlap(a,b):
    return max(max(0,min(a[2],b[2]+d)-max(a[0],b[0]+d))*max(0,min(a[3],b[3])-max(a[1],b[1])) for d in (-360,0,360))
def main():
    known,ex=exclusions();old=rows(EXISTING);old_bounds=np.array([a['bounds'] for a in old]);oldgroups={r['group_id'] for r in old};allrows=[];data_audits={}
    for name in ('fresh_gebco','fresh_gebco_exact'):
        bank=ROOT/name;audit=json.loads((bank/'audit.json').read_text());data_audits[name]=sha(bank/'audit.json');rr=rows(bank/'references.jsonl')
        assert len(rr)==audit['count'];z=np.load(bank/'elevation_m.npy',mmap_mode='r');q=np.load(bank/'quality_tid11.npy',mmap_mode='r');outer=np.load(bank/'elevation_m_outer2.npy',mmap_mode='r');oq=np.load(bank/'quality_tid11_outer2.npy',mmap_mode='r')
        for i,r in enumerate(rr):
            assert r['split']=='train' and r['group_id'] not in known and not any(overlap(r['bounds'],b) for b in ex)
            assert all(sha(Path(r[k]))==r[h] for k,h in [('elevation_path','file_sha256'),('tid_path','tid_sha256')])
            with rasterio.open(r['elevation_path']) as ds, rasterio.open(r['tid_path']) as td:
                v=ds.read(1);m=td.read(1)==11
                assert ds.crs.to_epsg()==4326 and ds.transform==td.transform and np.allclose(ds.bounds,r['bounds'],rtol=0,atol=1e-10) and v.dtype==np.float32 and v.shape==(512,512)
                assert np.isfinite(v).all() and (v<0).all() and (v>=-12000).all()
                assert np.array_equal(z[i],v[128:384,128:384]) and np.array_equal(q[i],m[128:384,128:384]) and q[i].mean()>=.95
                assert np.array_equal(outer[i],v.reshape(256,2,256,2).mean((1,3))) and np.array_equal(oq[i],m.reshape(256,2,256,2).all((1,3)))
            # Confirm exact old training footprints, not merely group ID novelty.
            x,y,X,Y=r['bounds']
            for d in (0,-360,360):
                assert not np.any((old_bounds[:,2]+d>x+1e-10)&(old_bounds[:,0]+d<X-1e-10)&(old_bounds[:,3]>y+1e-10)&(old_bounds[:,1]<Y-1e-10)),r['id']
            allrows.append(dict(**r,partial_bank=name))
    n=len(allrows);assert len({r['id'] for r in allrows})==len({r['center_pixel_sha256'] for r in allrows})==n
    max_overlap=0.;max_outer_cross_group=0.
    for i,x in enumerate(allrows):
        a=cb(x['bounds']);area=(a[2]-a[0])*(a[3]-a[1])
        for y in allrows[i+1:]:
            b=cb(y['bounds']);max_overlap=max(max_overlap,area_overlap(a,b)/area)
            if x['group_id']!=y['group_id']:max_outer_cross_group=max(max_outer_cross_group,area_overlap(x['bounds'],y['bounds']))
    assert max_overlap<=.25000001 and max_outer_cross_group<1e-10
    ids={r['group_id'] for r in allrows};packing=json.loads((ROOT/'tid_packing_upper.json').read_text());pc=packing['counts'];noaa=json.loads((ROOT/'noaa_catalog_audit.json').read_text());base=Path('outputs/tgrs_v21b_reliable_scale/ema_100.pt');baseline_sha=sha(base)
    assert baseline_sha=='7d94c79fe3eca638ff6d02e475d6759a84df474b4514a1e1388faccf70b5c8a9'
    (ROOT/'partial_references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allrows))
    data_audits['partial_references']=sha(ROOT/'partial_references.jsonl')
    cs=Counter('high_relief' if r['relief_p95_minus_p5_m']>=1500 else 'low_relief' if r['relief_p95_minus_p5_m']<200 else 'medium_relief' for r in allrows)
    receipt=dict(status='FAIL: v2.3 data gate; not an accepted training pool',scope='full global TID metadata; actual fresh train only; no sealed elevation, no training',target={'gebco_groups_min':400,'gebco_low_overlap_windows_min':20000,'survey_count_min':20,'survey_windows_min':10000,'total_windows_min':30000},actual={'old_train_groups':len(oldgroups),'old_train_dense_windows':len(old),'new_admitted_windows':n,'new_groups':len(ids),'combined_groups':len(oldgroups|ids),'raw_gebco_crops_old_plus_new':len(old)+n,'new_verified_highres_survey_count':0,'noaa_metadata_candidate_surveys':noaa['distinct_candidate_survey_ids'],'new_highres_crops':0},packing_upper=pc,actual_verification={'data_hashes':data_audits,'all_held_footprints_buffered':True,'all_old_train_footprints_disjoint':True,'max_new_pair_center_overlap_fraction':max_overlap,'cross_new_group_outer_overlap_deg2':max_outer_cross_group,'TID11_center_min':min(r['center_tid11_fraction'] for r in allrows),'spacing_m_range':[min(min(r['dx_m'],r['dy_m']) for r in allrows),max(max(r['dx_m'],r['dy_m']) for r in allrows)],'relief_proxy':dict(cs),'terrain_semantic_labels_not_verified':True},gates={'gebco_low_overlap_count':False,'gebco_group_count':len(oldgroups|ids)>=400,'highres_survey_count':False,'highres_window_count':False,'total_admitted':False,'start_training':False,'release_sealed_test':False},baseline_sha256=baseline_sha,monitoring='not started because training gate failed',source_locks={'original_candidate_lock':sha(ROLE),'old_train_metadata':sha(EXISTING),'global_tid_packing':sha(ROOT/'tid_packing_upper.json'),'noaa_catalog':sha(ROOT/'noaa_catalog_audit.json')})
    noaa_bank=ROOT/'noaa_surveys'; indep=noaa_bank/'independent_audit.json'
    if indep.exists():
        h=json.loads(indep.read_text());a=json.loads((noaa_bank/'audit.json').read_text());old_high=h['old_survey_crop_count'];nnew=h['candidate_windows'];raw_total=len(old)+n+old_high+nnew
        receipt['actual'].update(new_highres_native_numeric_surveys=h['provenance_distinct_surveys'],new_highres_crops=nnew,new_highres_strict_both_axis_25_100_crops=h['strict_both_axis_25_100_windows'],new_highres_explicit_vertical_metadata_surveys=h['source_vertical_crs_or_band_unit_explicit_surveys'],new_highres_crops_with_explicit_vertical_metadata=h['explicit_vertical_metadata_window_count'],old_highres_crops=old_high,raw_all_crops_old_plus_new=raw_total,raw_highres_share=(old_high+nnew)/raw_total)
        receipt['actual'].pop('new_verified_highres_survey_count',None)
        receipt['gates'].update(highres_candidate_survey_count=h['provenance_distinct_surveys']>=20,highres_vertical_metadata_complete=h['source_vertical_crs_or_band_unit_unspecified_surveys']==0,highres_survey_count=False,highres_window_count=nnew>=10000)
        receipt['source_locks'].update(noaa_native_bank=sha(noaa_bank/'audit.json'),noaa_independent_audit=sha(indep),noaa_catalog_grid_links=sha(ROOT/'noaa_grid_file_audit.json'))
        receipt['highres_partial_note']='New numeric grids are provisional, independently checked for native spacing, spatial isolation, array hashes and no duplicate source. Vertical metadata incomplete; raw counts are not final low-overlap total. One file per survey rather than exhaustive catalog downloads.'
    qc=ROOT/'noaa_surveys/visual_quality_review.json'
    if qc.exists():
        v=json.loads(qc.read_text());receipt['actual'].update(new_highres_quarantined_artifact_windows=v['obvious_grid_quarantined_windows'],new_highres_after_visual_quarantine_windows=v['candidate_windows_after_quarantine'],new_highres_after_visual_quarantine_surveys=v['surveys_after_quarantine'],new_highres_after_visual_quarantine_strict_both_axis_windows=v['strict_both_axis_windows_after_quarantine']);receipt['gates']['highres_full_visual_quality']=False;receipt['source_locks']['noaa_visual_review']=sha(qc)
    (ROOT/'audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    # Actual group positions, provenance only; reserved geography not plotted.
    oldpos={r['group_id']:((r['bounds'][0]+r['bounds'][2])/2,(r['bounds'][1]+r['bounds'][3])/2) for r in old}
    fig,ax=plt.subplots(figsize=(11,5.4),constrained_layout=True);p=np.array(list(oldpos.values()));ax.scatter(p[:,0],p[:,1],s=16,c='#969696',label=f'Existing train groups ({len(oldpos)})',alpha=.65)
    p=np.array([(r['lon'],r['lat']) for r in allrows]);ax.scatter(p[:,0],p[:,1],s=25,c='#007c91',label=f'New accepted windows ({n}; {len(ids)} groups)',alpha=.85);ax.set(xlim=(-180,180),ylim=(-90,90),xlabel='Longitude (°)',ylabel='Latitude (°)',title='GEBCO v2.3 partial expansion: train-only native windows');ax.grid(alpha=.22);ax.legend(loc='lower left');fig.savefig(ROOT/'fresh_train_geography.png',dpi=180);plt.close(fig)
    # Reference examples across the relief proxy spectrum, not model predictions.
    rr=sorted(allrows,key=lambda r:r['relief_p95_minus_p5_m']);ix=np.linspace(0,len(rr)-1,8,dtype=int)
    fig,axs=plt.subplots(2,4,figsize=(11,6),constrained_layout=True)
    for ax,i in zip(axs.flat,ix):
        r=rr[i]
        with rasterio.open(r['elevation_path']) as ds:v=ds.read(1)[128:384,128:384]
        gy,gx=np.gradient(v,r['dy_m'],r['dx_m']);light=(.7+(.5*gx+.5*gy))/np.sqrt(1+gx*gx+gy*gy);ax.imshow(light,cmap='gray',vmin=.45,vmax=.95);ax.set_title(f"{r['lat']:.1f}°, {r['lon']:.1f}°\nrelief {r['relief_p95_minus_p5_m']:.0f} m",fontsize=9);ax.axis('off')
    fig.suptitle('New accepted GEBCO training references (native metre grid; not predictions)');fig.savefig(ROOT/'fresh_train_reference_gallery.png',dpi=180);plt.close(fig)
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
