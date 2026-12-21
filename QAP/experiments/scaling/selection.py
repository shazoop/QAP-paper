"""Freeze a completed block's validation choices and neighbor rankings before its first test score."""
from functools import partial
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from common import BATCH, FIT, RAW, WIDTH, SIDES, load_sae, native, read, write, digest
from router import RATIOS, load_fit
from metrics import choose, positive_graph, validation_rankings, weights

@torch.inference_mode()
def freeze(block,out):
    candidates,choices,ranks,counts=[],[],[],[]
    val={}
    for side in ('z','u'):
        sae=load_sae(block,side,FIT)
        h=torch.cat([sae.codes(v) for v in native('discovery',block,side,RAW).split(BATCH)])
        val[side]=sparse.csr_matrix((h>0).cpu().numpy(),dtype=np.int32)
        n=sum((sae.codes(v)>0).sum(0) for v in native('train',block,side,RAW).split(BATCH))
        counts.extend(dict(block=block,side=side,feature=i,train_count=int(x)) for i,x in enumerate(n.tolist()))
        if side=='z': read_h=h.double()
        else: dec=sae.D.double()
    y=native('discovery',block,'u',RAW).double()
    pool=[]
    for i in range(len(RATIOS)):
        A,bias=load_fit(block,i,FIT)
        meta=read(FIT/f'convergence_{block}_{i}.json')
        assert meta['sha256']==digest(FIT/f'A_{block}_{i}.npz')
        assert meta['relative_kkt'] <= .01 and meta['relative_dual_gap'] <= .0001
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
    write(out/'selection_lock.json',{name:digest(out/name) for name in tables})


