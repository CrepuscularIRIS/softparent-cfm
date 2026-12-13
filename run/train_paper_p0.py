"""P0/P1 matched independent continuation arms; same locked train/dev and original 67,020-step budget."""
import argparse,copy,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from learning.reliable_correctable_flow import CorrectableScaleUNet,training_pair
from train_reliable_v21b import approx_coarse,propose,mask_native,WIDTHS,SEED
from data_module.product_pairs import coarse_field,SOURCE
from train_gebco_unet_flow import dev_cases,save
from eval_v231 import run as eval_node
from prepare_v231_training_lock import ROOT,OUT as DATA_LOCK,BANK,CTX,OLD,NOAA,PAIR,INIT

OUT=Path('outputs/tgrs_benchmark_p0_v1')/os.environ['P0_ARM'];LOCK=DATA_LOCK/'TRAIN_LOCK.json';WARMUP=1500;LR=7.5e-5;EMA=.999;PILOT=200;TARGET_HOURS=8.0;LOG_EVERY=100;CKPT_EVERY=1000

STOP_STEP=67020
ORIGINAL=Path('outputs/tgrs_v231_global_scale')
from p0_modes import install,hard_pair,hard_velocity
ARM=os.environ['P0_ARM']
DESCRIPTIONS={'direct':'No generated parent conditioning at training; direct native-resolution CFM sampling, with otherwise identical multi-resolution training examples, RNG draws and optimizer budget','hard':'Hard feasible parent average at training and inference; project endpoint/base, tangent noise and velocity, retain original condition channels and true fine observations; parent proposal online uses hard sampler','no_floor':'Disable the reliability-dependent metric scale floor only, including parent proposal; retain innovation scale, disagreement scale and all other physical operators'}
install(ARM)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def d4(x,k):
    x=torch.rot90(x,k%4,(-2,-1));return torch.flip(x,(-1,)) if k>=4 else x
def d4_fields(y,q,sp,c,k):
    return d4(y,k),d4(q,k),sp.flip(-1) if k%2 else sp,None if c is None else d4(c,k)

class IndexStream:
    """Pass-wise permutation; both ranks use disjoint slice of the same global draw."""
    def __init__(self,n,seed,batch,rank):self.n=n;self.seed=seed;self.b=batch;self.rank=rank;self.cache={}
    def perm(self,cycle):
        if cycle not in self.cache:
            self.cache={cycle:torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+cycle))}
        return self.cache[cycle]
    def get(self,i):
        g=2*self.b;start=i*g;cycle,start=divmod(start,self.n);a=self.perm(cycle)[start:start+g]
        if len(a)<g:a=torch.cat((a,self.perm(cycle+1)[:g-len(a)]))
        assert len(a)==g;return a[self.rank::2].cuda(non_blocking=True)

def gpu_array(p):return torch.from_numpy(np.load(p,mmap_mode='c')).cuda()

def load_train():
    lock=read(LOCK);assert lock['status']=='TRAIN_AUTHORIZED_V231';old=[json.loads(l) for l in (BANK/'references.jsonl').open()];assert len(old)==12480 and all(r['split']=='train' for r in old)
    zz=[gpu_array(BANK/'elevation_m.npy')];qq=[gpu_array(BANK/'quality_tid11.npy')];oo=[gpu_array(CTX/'z2.npy')];oq=[gpu_array(CTX/'q2.npy')];rr=list(old)
    for name in ('fresh_gebco','fresh_gebco_exact'):
        p=ROOT/name;zz.append(gpu_array(p/'elevation_m.npy'));qq.append(gpu_array(p/'quality_tid11.npy'));oo.append(gpu_array(p/'elevation_m_outer2.npy'));oq.append(gpu_array(p/'quality_tid11_outer2.npy'));rr.extend(json.loads(l) for l in (p/'references.jsonl').open())
    z=torch.cat(zz);q=torch.cat(qq);o=torch.cat(oo);oq2=torch.cat(oq);del zz,qq,oo,oq;assert len(z)==12557==len(q)==len(o)==len(oq2);sp=torch.tensor([[r['dx_m'],r['dy_m']] for r in rr],device='cuda',dtype=torch.float32)
    with np.load(PAIR/'train.npz') as f:assert np.array_equal(f['ids'],[r['id'] for r in old]);nodes=list(f['nodes']);off=list(f['offset'])
    etopo=np.memmap(SOURCE,dtype='>i2',mode='r',shape=(2160,4320))
    for r in rr[len(old):]:
        west,south,east,north=r['bounds'];px=(east-west)/512;py=(north-south)/512;assert abs(px-1/240)<1e-8 and abs(py-1/240)<1e-8
        x=((west+128.5*px)%360)*12;y=(90-north+128.5*py)*12;ix,iy=int(np.floor(x)),int(np.floor(y));assert 0<=iy<=2160-16
        nodes.append(etopo[iy:iy+16,(ix+np.arange(16))%4320].astype(np.int16));off.append([x-ix,y-iy])
    nodes=torch.from_numpy(np.stack(nodes)).cuda();off=torch.tensor(np.asarray(off,np.float32),device='cuda');h={}
    for s in (128,256):
        suffix='' if s==256 else '128';take=np.array(lock['highres_index'][str(s)]['take'],dtype=np.int64)
        high=np.concatenate((np.load(OLD/f'z{suffix}.npy',mmap_mode='r'),np.load(NOAA/f'z{s}.npy',mmap_mode='r')[take]));hs=np.concatenate((np.load(OLD/f'spacing{suffix}.npy'),np.load(NOAA/f'spacing{s}.npy')[take]));h[s]=(torch.from_numpy(high).cuda(),torch.from_numpy(hs).cuda());assert len(high)==len(hs)==sum(lock['highres_index'][str(s)][k] for k in ('old','new'))
    assert sum(len(v[0]) for v in h.values())==2055;torch.cuda.empty_cache();return z,q,o,oq2,sp,nodes,off,h

def lr_at(step,total):
    if step<WARMUP:return LR*(step+1)/WARMUP
    return LR*(.07+.93*(1+math.cos(math.pi*(step-WARMUP)/max(1,total-WARMUP-1)))/2)

def schedule(step):
    cycle,pos=divmod(step,5)
    if pos<3:return 'g',cycle*3+pos,0
    h=cycle*2+pos-3;return ('h256',h//5,256) if h%5==0 else ('h128',h-h//5-1,128)

def main(batch):
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl',timeout=__import__('datetime').timedelta(minutes=30));assert dist.get_world_size()==2
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.set_num_threads(2);torch.manual_seed(SEED)
    OUT.mkdir(parents=True,exist_ok=True);protocol=dict(scope='training + frozen dev only, sealed GEBCO and external untouched',data_lock_sha256=sha(LOCK),init_sha256=sha(INIT),seed=SEED,params=39202945,widths=list(WIDTHS),batch_per_GPU=batch,global_batch=2*batch,precision='BF16/TF32',optimizer='AdamW fused',lr=LR,ema=EMA,warmup_steps=WARMUP,plan_training_hours=TARGET_HOURS,pilot_steps=PILOT,training_objective='pure normalized residual CFM velocity MSE on eligible unknown pixels; no auxiliary; observation-only parent proposal',sampling='3 GEBCO:2 survey updates every 5, uniform shuffled passes within domain; highres size128:256 4:1 approximates bank share; D4 all fields and odd-rot spacing swap',data={'GEBCO':12557,'groups':195,'survey':2055,'survey_count':26},evaluation='22 groups x4/x8 + 52 pre-existing actual coarse conditions, 16 matched draws, 32 steps/scale; 4 time-budget step milestones')
    original=read(ORIGINAL/'protocol.json')
    assert sha(LOCK)==original['data_lock_sha256'] and sha(INIT)==original['init_sha256'] and batch==original['batch_per_GPU']
    protocol.update(scope='P0/P1 training and pre-existing 22 dev groups and external dev only',intervention=DESCRIPTIONS[ARM],stop_step=STOP_STEP,original_lr_schedule_total=89360,matched_original_protocol=original)
    if rank==0:
        if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
        else:save(OUT/'protocol.json',protocol)
    dist.barrier()
    model=CorrectableScaleUNet(WIDTHS).to(device='cuda',memory_format=torch.channels_last);ck=torch.load(INIT,map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);del ck;ddp=DDP(model,device_ids=[rank],gradient_as_bucket_view=True);ema=copy.deepcopy(model).eval().requires_grad_(False);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True);rng=torch.Generator(device='cuda').manual_seed(SEED+rank)
    z,q,o,oq,spacing,nodes,offset,h=load_train();streams={'g':IndexStream(len(z),SEED+10000,batch,rank),'h128':IndexStream(len(h[128][0]),SEED+20000,batch,rank),'h256':IndexStream(len(h[256][0]),SEED+30000,batch,rank)}
    state={'step':0,'train_seconds':0.,'history':[],'counts':{'g':0,'h128':0,'h256':0},'d4_count':[0]*8};total=89360;milestones=[22340,44680,67020]
    if rank==0 and not (OUT/'budget.json').exists():save(OUT/'budget.json',dict(total_steps=total,stop_step=STOP_STEP,milestones=milestones,global_batch=2*batch,scope='match original selected 75% training steps and original LR denominator'))
    dist.barrier()
    if (OUT/'latest.pt').exists():
        ck=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt']);rng.set_state(ck['rng'][rank]);state=ck['state'];del ck
    cases=list(dev_cases());assert len(cases)==22 and all(c['row']['split']=='dev' for c in cases)
    pm=list(model.parameters());pe=list(ema.parameters());levels=(1,2,2,4,4,8);ratios=(2,4,8,4,16,8);running=torch.zeros((),device='cuda');count=0;torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    def checkpoint():
        meta=[None,None];dist.all_gather_object(meta,rng.get_state().cpu());
        if rank==0:save(OUT/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),state=state,rng=meta))
        dist.barrier()
    def evaluate(step):
        node=milestones.index(step)+1;root=OUT/f'node{node*25:03d}';root.mkdir(exist_ok=True)
        if rank==0:
            save(OUT/'status.json',dict(status='evaluating',step=step,total_steps=total,node=node*25,train_seconds=state['train_seconds'],pid=os.getpid()))
            if not (root/'ema.pt').exists():save(root/'ema.pt',dict(step=step,widths=WIDTHS,model=ema.state_dict()))
        dist.barrier();eval_node(ema,cases,rank,root);dist.barrier()
    if total and state['step'] in milestones:
        root=OUT/f'node{(milestones.index(state["step"])+1)*25:03d}'
        if not (root/'summary.json').exists():evaluate(state['step'])
    while state['step']<STOP_STEP:
        step=state['step'];key,i,size=schedule(step);ii=streams[key].get(i);ratio_val=ratios[step%len(ratios)];co=None
        if key=='g':
            lv=levels[i%len(levels)];real=i%6==0
            if real:
                lv=(1,2,4)[(i//6)%3];yy=z[ii,None];quality=q[ii,None];co=coarse_field(nodes[ii],offset[ii]);sp=spacing[ii]*lv
                if lv>1:yy=F.avg_pool2d(yy,lv);quality=F.avg_pool2d(quality.float(),lv)==1;co=F.avg_pool2d(co,lv)
                ratio_val=20./lv
            else:
                yy=z[ii,None] if lv==1 else o[ii,None];quality=q[ii,None] if lv==1 else oq[ii,None];sp=spacing[ii]*lv;f=1 if lv in (1,2) else lv//2
                if f>1:yy=F.avg_pool2d(yy,f);quality=F.avg_pool2d(quality.float(),f)==1
        else:
            zz,hs=h[size];yy=zz[ii,None];f=min((1,2,2,4)[i%4],size//32);sp=hs[ii]*f
            if f>1:yy=F.avg_pool2d(yy,f)
            quality=torch.ones_like(yy,dtype=torch.bool)
        K=(step+rank*3)%8;yy,quality,sp,co=d4_fields(yy,quality,sp,co,K)
        opt.param_groups[0]['lr']=lr_at(step,total or 100000);mask,present=mask_native(yy,quality,rng);b=len(yy);ratio=yy.new_full((b,1,1,1),ratio_val);fine=torch.where(mask,yy,0.)
        biased=co is not None or step%3==0;uncertain=torch.full_like(present,biased);coarse=co if co is not None else approx_coarse(yy,int(ratio_val),mask,rng,biased);coarse=torch.where(present,coarse,0.)
        has=torch.full_like(present,ratio_val>=4)&(torch.rand((b,1,1,1),device='cuda',generator=rng)>.15)
        parent=propose(ema,coarse,present,fine,mask,sp,ratio,has,rng,online=step%4==0 and ratio_val>=4,uncertain=uncertain)
        if ARM=='direct':has=torch.zeros_like(has)
        noise=torch.randn(yy.shape,device='cuda',generator=rng);t=torch.rand(b,1,1,1,device='cuda',generator=rng);features,base,s,x,v=(hard_pair if ARM=='hard' else training_pair)(yy,mask,coarse,present,parent,has,ratio,sp,uncertain,noise,t)
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=ddp(x,t,features,sp)
        if ARM=='hard':pred=hard_velocity(pred,mask,has)
        eligible=quality&~mask;loss=((pred-v).square()*eligible).sum()/eligible.sum().clamp_min(1);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
        with torch.no_grad():torch._foreach_lerp_(pe,pm,1-EMA)
        running.add_(loss.detach());count+=1;state['step']+=1;state['counts'][key]+=1;state['d4_count'][step%8]+=1
        step=state['step'];report_due=step%LOG_EVERY==0 or step==PILOT or (total and step in milestones)
        if report_due:
            dist.all_reduce(running);val=float(running)/(count*2);assert math.isfinite(val);elapsed=time.monotonic()-start;state['train_seconds']+=elapsed;throughput=count*batch*2/elapsed
            if step==PILOT and total is None:
                # Fixed after 200 actual optimization steps; use measured second 100-step interval.
                total=max(8000,int(TARGET_HOURS*3600*count/elapsed)//20*20);milestones=[total*i//4 for i in (1,2,3,4)]
                if rank==0:save(OUT/'budget.json',dict(total_steps=total,milestones=milestones,target_training_hours=TARGET_HOURS,pilot_steps=PILOT,pilot_steady_seconds=elapsed,pilot_samples_sec=throughput,batch_global=2*batch))
                dist.barrier();bud=read(OUT/'budget.json');total=bud['total_steps'];milestones=bud['milestones']
            mem=[None,None];dist.all_gather_object(mem,float(torch.cuda.max_memory_allocated()/2**30));info=dict(status='training',step=step,total_steps=STOP_STEP,loss=val,lr=opt.param_groups[0]['lr'],train_seconds=state['train_seconds'],samples_sec=throughput,eta_hours=(STOP_STEP-step)*elapsed/count/3600 if total else None,peak_allocated_GiB=mem,source_updates=dict(state['counts']),D4_counts=list(state['d4_count']),pid=os.getpid());state['history'].append(info)
            if rank==0:save(OUT/'status.json',info);save(OUT/'history.json',state['history']);print('TRAIN',json.dumps(info),flush=True)
            running.zero_();count=0;start=time.monotonic()
        if step==PILOT or step%CKPT_EVERY==0 or (total and step in milestones):checkpoint();start=time.monotonic()
        if total and step in milestones:evaluate(step);start=time.monotonic()
    if rank==0:
        save(OUT/'stop.json',dict(step=state['step'],reason='fixed_budget_complete',training_seconds=state['train_seconds'],counts=state['counts'],milestones=milestones,all_nodes_complete=all((OUT/f'node{x:03d}'/'summary.json').exists() for x in (25,50,75))))
        save(OUT/'status.json',dict(status='complete',step=state['step'],total_steps=STOP_STEP,train_seconds=state['train_seconds']))
    dist.destroy_process_group()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,default=56);a=p.parse_args();main(a.batch)
