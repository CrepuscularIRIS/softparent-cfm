"""Durable development-only milestone report; sealed tests require final visual gate."""
import json
from pathlib import Path
O=Path('outputs/tgrs_v231_global_scale')
def read(p):return json.loads(p.read_text())
def main():
    protocol=read(O/'protocol.json');budget=read(O/'budget.json');stop=read(O/'stop.json');nodes={i:read(O/f'node{i:03d}'/'summary.json') for i in (25,50,75,100)};assert stop['all_nodes_complete']
    counts=stop['counts'];assert counts['g']*2==(counts['h128']+counts['h256'])*3
    lines=['# v2.3.1 开发集长训验收','',f"双卡 {protocol['global_batch']} batch · {stop['step']} 更新 · 实际训练 {stop['training_seconds']/3600:.2f} 小时 · GEBCO / 高分 = 60% / 40%。",'','| 节点 | 融合×4 RMSE | 融合×8 RMSE | VS×8 | 原覆盖×8 | ETOPO20 | NA180规则 | NA180真实 | AT50-38规则 | AT50-38真实 | 数值门槛 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    names=['ETOPO20','NA180/real_coarse_band','NA180/real_coarse_real_mask','AT50-38/real_coarse_band','AT50-38/real_coarse_real_mask'];b=nodes[100]['baseline'];lines.append('| frozen v2.1b | '+' | '.join(f'{x:.4f}' for x in [b['fusion4']['rmse'],b['fusion8']['rmse'],b['fusion8']['vs'],b['fusion8']['coverage']]+[b[k]['rmse'] for k in names])+' | — |')
    for i,x in nodes.items():
        m=x['metrics'];vals=[m['fusion4']['rmse'],m['fusion8']['rmse'],m['fusion8']['vs'],m['fusion8']['coverage']]+[m[k]['rmse'] for k in names];lines.append(f'| {i}% | '+' | '.join(f'{v:.4f}' for v in vals)+f" | {'PASS' if x['quantitative_pass'] else 'FAIL'} |")
    lines+=['','所有节点均仅使用原冻结开发组与已查看外部条件；精细观测逐像元保持。视觉硬门槛未自动判定，不能据数值单独开启封存集。','',f"最终节点数值判定：{'PASS' if nodes[100]['quantitative_pass'] else 'FAIL'}。",'','最终选择依据全部开发数值和目视验收，不把更晚的节点自动当作更好模型。']
    (O/'README.md').write_text('\n'.join(lines)+'\n');(O/'final_numerical_gate.json').write_text(json.dumps(dict(status='needs_visual_review' if any(x['quantitative_pass'] for x in nodes.values()) else 'no_numeric_pass',nodes={str(i):x['quantitative_pass'] for i,x in nodes.items()},sealed_test_opened=False),indent=2)+'\n')
if __name__=='__main__':main()
