"""Local 30-minute monitor; exits on supervisor completion or fatal failure."""
import argparse,json,math,os,subprocess,time
from pathlib import Path
OUT=Path('outputs/tgrs_v231_global_scale')
def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return None
def alive(pid):
    try:os.kill(pid,0);return True
    except OSError:return False
def main(pid,interval):
    seen=set();last_step=None;unchanged=0
    while True:
        state=read(OUT/'status.json') or {};stop=read(OUT/'stop.json');supervisor=read(OUT/'supervisor.json') or {};now=time.time();cmd=['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu','--format=csv,noheader,nounits'];gpu=subprocess.run(cmd,capture_output=True,text=True,check=False).stdout.strip().splitlines();step=state.get('step');unchanged=unchanged+1 if step is not None and step==last_step and state.get('status')=='training' else 0;last_step=step
        nodes={x:read(OUT/f'node{x:03d}'/'summary.json') for x in (25,50,75,100)};new={str(x):v for x,v in nodes.items() if v and x not in seen};seen.update(x for x,v in nodes.items() if v)
        event=dict(timestamp=time.strftime('%Y-%m-%dT%H:%M:%S%z'),supervisor_alive=alive(pid),gpu=gpu,status=state,alerts=[],new_node_summaries=new)
        if state.get('loss') is not None and not math.isfinite(state['loss']):event['alerts'].append('nonfinite_loss')
        if unchanged>=2:event['alerts'].append('training_step_not_changing_60min')
        if not alive(pid) and not stop:event['alerts'].append('supervisor_not_alive_before_complete')
        if supervisor.get('status')=='failed':event['alerts'].append('training_supervisor_failed')
        if state.get('status')=='training' and len(gpu)==2:
            try:
                if all(int(x.split(',')[2].strip())==0 for x in gpu) and unchanged>=1:event['alerts'].append('both_gpus_idle_and_step_unchanged')
            except ValueError:pass
        with (OUT/'monitor.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        if stop or supervisor.get('status') in ('complete','failed') or not alive(pid):break
        time.sleep(interval)
    (OUT/'monitor_stop.json').write_text(json.dumps(dict(reason='training terminated or completed',timestamp=time.strftime('%Y-%m-%dT%H:%M:%S%z')),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--interval',type=int,default=1800);a=p.parse_args();main(a.pid,a.interval)
