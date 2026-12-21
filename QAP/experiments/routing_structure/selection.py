"""Freeze discovery-only router selections, pair rankings and high-read cutoffs."""
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from data import BUDGETS, LAYERS, OUT, PHASE1, RAW, WIDTH, codes_path, load_sae, pilot, read, write
from common import native
from router import load_fit

ORIENTATIONS = ('out','in')


def weights(layer, index):
    with np.load(RAW/f'A_{layer}_{index}.npz') as table:
        return (table['out'],table['src'],table['weight'])


def positive_graph(layer, index, alive, direction, weight_loader=weights):
    dest,src,weight=weight_loader(layer,index)
    focal,neighbors=(src,dest) if direction=='out' else (dest,src)
    valid=(weight>0) & alive[neighbors]
    return sparse.csr_matrix((np.ones(valid.sum(),dtype=np.int16),(focal[valid],neighbors[valid])),shape=(WIDTH,WIDTH))


def rank_pair(neighbors, counts, focal_n):
    if focal_n==0 or len(neighbors)<2: return None
    order=np.lexsort((neighbors,-counts[neighbors]))
    return neighbors[order[:2]]


def choose(candidates, budget):
    eligible=[r for r in candidates if r['degree']<=budget]
    return min(eligible,key=lambda r:(r['validation_mse'],r['degree'],r['router'])) if eligible else None


def validation_rankings(layer,index,counts,val_r,val_w,co,graph_loader):
    rankings=[]
    for direction in ORIENTATIONS:
        outgoing=direction=='out'
        side='u' if outgoing else 'z'
        alive=counts[(counts.block==layer)&(counts.side==side)].sort_values('feature').train_count.to_numpy()>0
        graph=graph_loader(layer,index,alive,direction)
        support=(val_r if outgoing else val_w).getnnz(axis=0)
        values=co if outgoing else co.T
        for f in range(WIDTH):
            neighbors=graph.indices[graph.indptr[f]:graph.indptr[f+1]]
            pair=rank_pair(neighbors,values[f],support[f])
            row=dict(block=layer,router=index,direction=direction,feature=f,degree=len(neighbors),
                     val_n=support[f],j1=-1,j2=-1,val_n1=0,val_n2=0,val_p1=np.nan,val_p2=np.nan)
            if pair is not None:
                j,k=pair
                row.update(j1=j,j2=k,val_n1=values[f,j],val_n2=values[f,k],
                           val_p1=values[f,j]/support[f],val_p2=values[f,k]/support[f])
            rankings.append(row)
    return rankings


@torch.inference_mode()
def freeze():
    torch.set_float32_matmul_precision('highest')
    lock=read(PHASE1/'frozen_path.json')
    counts=pd.read_csv(OUT/'training_counts.csv.gz')
    candidates=[]; selections=[]; rankings=[]; cutoffs=[]
    for layer in LAYERS:
        read_codes=sparse.load_npz(codes_path('discovery',layer,'z')).tocsc()
        write_codes=sparse.load_npz(codes_path('discovery',layer,'u')).tocsc()
        h=torch.from_numpy(read_codes.toarray(order='C')).cuda().double()
        u=native('discovery',layer,'u').double()
        decoder=load_sae(layer,'u').D.double()
        local=[]
        for item in (r for r in lock['fits'] if r['layer']==layer):
            index=item['index']
            assert pilot.digest(RAW/f'A_{layer}_{index}.npz')==item['sha256']
            _,_,w=weights(layer,index)
            A,b=load_fit(layer,index)
            error=float(((b+(h@A.T)@decoder-u).square()).mean())
            local.append(dict(block=layer,router=index,sha256=item['sha256'],penalty=item['lambda'],
                nonzero=len(w),degree=len(w)/WIDTH,positive=int((w>0).sum()),
                positive_fraction=float((w>0).mean()) if len(w) else np.nan,validation_mse=error))
        candidates.extend(local)
        val_r=(read_codes>0).astype(np.int32)
        val_w=(write_codes>0).astype(np.int32)
        co=(val_r.T@val_w).toarray()
        for j in range(WIDTH):
            positive=read_codes.data[read_codes.indptr[j]:read_codes.indptr[j+1]]
            cutoffs.append((layer,j, np.quantile(positive,.75,method='linear') if len(positive) else np.nan))
        distinct=set()
        for budget in BUDGETS:
            best=choose(local,budget)
            assert best is not None  # verified intercept-only candidate in this path
            selections.append(dict(**best,budget=budget,feasible=True))
            distinct.add(best['router'])
        for index in sorted(distinct):
            rankings.extend(validation_rankings(layer,index,counts,val_r,val_w,co,positive_graph))
    pd.DataFrame(candidates).to_csv(OUT/'candidates.csv',index=False)
    pd.DataFrame(selections).to_csv(OUT/'routers.csv',index=False)
    pd.DataFrame(rankings).to_csv(OUT/'validation_pairs.csv.gz',index=False)
    pd.DataFrame(cutoffs,columns=['block','feature','cutoff']).to_csv(OUT/'high_cutoffs.csv',index=False)
    write(OUT/'selection_lock.json',{p:pilot.digest(OUT/p) for p in
        ('gate.json','routers.csv','candidates.csv','validation_pairs.csv.gz','high_cutoffs.csv','training_counts.csv.gz')})
