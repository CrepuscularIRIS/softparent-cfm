import argparse,torch
import sr3_ddpm_final_eval as E
from train_v231_paired_seed import ROOT,SEEDS

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',required=True,type=int,choices=SEEDS);p.add_argument('--role',required=True,choices=list(E.COUNTS)+['calibrate']);p.add_argument('--rank',type=int,default=0);a=p.parse_args()
    E.O=ROOT/'sr3_ddpm'/f'seed{a.seed}'
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    if a.role=='calibrate':E.calibrate()
    else:E.run(a.role,a.rank)
