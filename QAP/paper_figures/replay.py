"""Recompute Gemma and 7B per-feature counts after running the native experiments."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments/scaling"))
from common import FIT, RAW, LAYERS, read, digest
import metrics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", choices=["7b", "gemma"])
mode = parser.parse_args().model
large = mode == "7b"
out = root/"runs/paper_figures"
out.mkdir(exist_ok=True, parents=True)
torch.set_float32_matmul_precision("highest")
if large:
    masks = read(root/"experiments/scaling/results/test_samples.json")
    raw, native = FIT, RAW
else:
    raw = native = root/"runs/phase5/gemma"
for b in (LAYERS if large else [0,3,8,14,19,25]):
    results=root/(f'experiments/scaling/results/blocks/{b}' if large else 'experiments/generalization/results/gemma')
    def table(name):
        df=pd.read_csv(results/name)
        return df[df.block==b] if 'block' in df else df
    for filename,expected in read(results/'selection_lock.json').items():
        assert digest(results/filename)==expected
    router=table('routers.csv').query('budget==4').iloc[0]
    ap=raw/f'A_{b}_{int(router.router)}.npz'
    assert digest(ap)==router.sha256
    w=np.load(ap)
    codes={}
    dictionaries={}
    for s in ['z','u']:
        ck=torch.load(raw/f'sae_{b}_{s}.pt',weights_only=True,map_location='cuda')
        dictionaries[s]=ck
        target=torch.from_numpy(np.load(native/f'test_{b}_{s}.npy')).cuda()
        parts=[]
        for x in target.split(256):
            vals,ix=(((x-ck['center'])/ck['scale'])@ck['W'].T+ck['c']).topk(16)
            parts.append(torch.zeros((len(x),len(ck['c'])),device='cuda').scatter_(1,ix,vals.clamp_min(0)).cpu().numpy())
        codes[s]=np.concatenate(parts)
    ranks=table('validation_pairs.csv.gz').query('router==@router.router')
    train=table('training_counts.csv.gz')
    for sample,idx in ([('matched',np.array(masks['matched_rows'])),('expanded',slice(None))] if large else [('ordinary',slice(None))]):
        observed={s:c[idx].T for s,c in codes.items()}
        width=len(observed['z'])
        metrics.WIDTH=width
        alive={s:train.query('side==@s').sort_values('feature').train_count.to_numpy()>0 for s in codes}
        row=table('structure.csv')
        if large:row=row[row['sample']==sample]
        row=row.iloc[0]
        A=torch.zeros((width,width),device='cuda',dtype=torch.float64)
        A[w['out'],w['src']]=torch.tensor(w['weight'],device='cuda')
        deletion,mse=metrics.deletion_table(torch.tensor(observed['z'].T,device='cuda').double(),target[idx].double(),dictionaries['u']['D'].double(),A,torch.tensor(w['bias'],device='cuda'),alive['z']&((observed['z']>0).sum(1)>=48),alive['u'])
        if large:print('single-block diagnostics',sample,b,len(deletion),row.edges,int((deletion.D>0).sum()),row.helpful,mse,flush=True)
        assert len(deletion)==row.edges and (deletion.D>0).sum()==row.helpful
        if sample!='expanded':np.testing.assert_allclose(mse,table('quality.csv').query('cap==4').mse.item(),rtol=1e-5)
        for direction,s,d,tag in [('out','z','u','fanout'),('in','u','z','reuse')]:
            graph=metrics.positive_graph(b,0,alive[d],direction,lambda *_:(w['out'],w['src'],w['weight']))
            focal=np.flatnonzero(alive[s]&((observed[s]>0).sum(1)>=48))
            detail,summary,_=metrics.tails(metrics.neighbor_counts(graph,observed[d]),observed[s],focal,np.diff(graph.indptr))
            pair=metrics.score_pairs(ranks.query('direction==@direction').set_index('feature'),focal,observed[s],observed[d],None,48,True).query('retained')
            np.testing.assert_allclose(summary.iloc[1].corrected,row[tag],atol=1e-9)
            assert len(pair)==row[tag+'_supported']
            if direction=='in':np.testing.assert_allclose(pair.E.median(),row.median_exclusivity)
            prefix=f'{mode}_{sample}_{b}_{direction}'
            pair.to_csv(out/(prefix+'_pairs.csv.gz'),index=False)
            detail.query('T<=16').to_csv(out/(prefix+'_tails.csv.gz'),index=False)
    print(mode,b,'verified',flush=True)
