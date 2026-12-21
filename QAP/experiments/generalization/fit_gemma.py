"""Reuse the exact Phase 1 training path, then freeze Gemma validation selections."""
from functools import partial
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from settings import BATCH, GEMMA, RAW, RESULTS, WIDTH, load_sae, native, pilot, read, write
from router import RATIOS, fit, load_fit
from polish import polish
from selection import choose, positive_graph, validation_rankings
from train import train


def weights(block,index):
    with np.load(RAW/f'A_{block}_{index}.npz') as a:
        return a['out'],a['src'],a['weight']


@torch.inference_mode()
def freeze():
    out=RESULTS/'gemma'
    candidates,choices,ranks,counts=[],[],[],[]
    for block in GEMMA:
        val={}
        for side in ('z','u'):
            sae=load_sae(block,side,RAW)
            h=torch.cat([sae.codes(v) for v in native('discovery',block,side,RAW).split(BATCH)])
            val[side]=sparse.csr_matrix((h>0).cpu().numpy(),dtype=np.int32)
            n=sum((sae.codes(v)>0).sum(0) for v in native('train',block,side,RAW).split(BATCH))
            counts.extend(dict(block=block,side=side,feature=i,train_count=int(x)) for i,x in enumerate(n.tolist()))
            if side=='z': read_h=h.double()
            else: dec=sae.D.double()
        y=native('discovery',block,'u',RAW).double()
        pool=[]
        for i in range(len(RATIOS)):
            A,bias=load_fit(block,i,RAW)
            meta=read(RAW/f'convergence_{block}_{i}.json')
            nonzero=int(torch.count_nonzero(A))
            pool.append(dict(block=block,router=i,penalty=meta['lambda'],sha256=meta['sha256'],degree=nonzero/WIDTH,
                nonzero=nonzero,positive=int((A>0).sum()),validation_mse=float((bias+(read_h@A.T)@dec-y).square().mean()),
                refinement_batches=meta.get('refinement_batches',0),
                **{k:meta[k] for k in ('ratio','iterations','relative_kkt','relative_dual_gap')}))
        candidates.extend(pool)
        for budget in (1,4,16):
            best=choose(pool,budget)
            assert best is not None
            choices.append(dict(**best,budget=budget))
            if budget==4:
                co=(val['z'].T@val['u']).toarray()
                graph=partial(positive_graph,weight_loader=weights)
                ranks.extend(validation_rankings(block,best['router'],pd.DataFrame(counts),val['z'],val['u'],co,graph))
    tables={'routers.csv':choices,'candidates.csv':candidates,'training_counts.csv.gz':counts,'validation_pairs.csv.gz':ranks}
    for name,rows in tables.items(): pd.DataFrame(rows).to_csv(out/name,index=False)
    write(out/'selection_lock.json',{name:pilot.digest(out/name) for name in tables})


if __name__=='__main__':
    out=RESULTS/'gemma'
    out.mkdir(exist_ok=True)
    for split in ('train','discovery'):
        for name,expected in read(RAW/f'{split}_native.json').items(): assert pilot.digest(RAW/name)==expected
    for b in GEMMA:
        for s in ('z','u'): train(b,s,RAW,out)
        torch.set_float32_matmul_precision('highest')
        fit(b,RAW,polish=polish)
    freeze()
