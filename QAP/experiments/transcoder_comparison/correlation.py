"""Training-only Pearson support selection and restricted least squares in native units."""
import sys

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from transcoders import HERE, LAYERS, RAW, RESULTS, WEIGHTS, WIDTH, pilot, read, write
from common import load_sae, native
sys.path.insert(0,str(HERE.parent/'routing_structure'))
from data import codes_path

DEGREES=(.25,.5,1,2,4,8,16)


def restricted_fit(qg, rg, cross, i, j):
    # In the standardized coordinates each coefficient has unit diagonal Hessian.
    # Evaluate the restricted normal equations without building an edges-squared array.
    order=torch.argsort(i*WIDTH+j)
    i,j=i[order],j[order]
    indptr=torch.cat([i.new_zeros(1),i.bincount(minlength=WIDTH).cumsum(0)])
    def support(v):
        return torch.sparse_csr_tensor(indptr,j,v,(WIDTH,WIDTH),device=v.device)
    template=support(torch.ones_like(i,dtype=qg.dtype))
    def apply(v):
        # A @ G_read, then selected entries of G_write @ (A @ G_read).
        right=torch.sparse.mm(support(v),rg)
        return torch.sparse.sampled_addmm(template,qg,right,beta=0).values()
    rhs=cross[i,j]
    v=torch.zeros_like(rhs)
    residual=rhs.clone()
    p=residual.clone()
    rr=residual.dot(residual)
    denom=max(float(rhs.norm()),1e-30)
    for step in range(1,6001):
        if float(rr.sqrt()) <= 1e-8*denom:
            break
        ap=apply(p)
        alpha=rr/p.dot(ap)
        v+=alpha*p
        residual-=alpha*ap
        rr_new=residual.dot(residual)
        p=residual+(rr_new/rr)*p
        rr=rr_new
    gradient=float((apply(v)-rhs).norm())/denom
    if not np.isfinite(gradient) or gradient>1e-7:
        raise ArithmeticError(f'restricted normal equations residual {gradient}, {step} iterations')
    return i,j,v,gradient,step


@torch.inference_mode()
def prepare(block):
    read_sae,write_sae=(load_sae(block,s) for s in ('z','u'))
    def codes(side,sae):
        return torch.cat([sae.codes(x) for x in native('train',block,side).split(256)]).double()
    r,w=codes('z',read_sae),codes('u',write_sae)
    rbar,wbar=r.mean(0),w.mean(0)
    r-=rbar
    w-=wbar
    rs,ws=r.square().mean(0).sqrt(),w.square().mean(0).sqrt()
    valid=(ws[:,None]>0)&(rs>0)
    rs=torch.where(rs>0,rs,1.)
    r/=rs
    w/=torch.where(ws>0,ws,1.)
    corr=(w.T@r)/len(r)
    # Stable sort of row-major entries gives write ID, then read ID for ties.
    order=torch.argsort(corr.abs().masked_fill(~valid,-1).flatten(),descending=True,stable=True)
    order=order[:min(int(valid.sum()),WIDTH*max(DEGREES))]
    del w
    y=native('train',block,'u').double()
    ybar=y.mean(0)
    y-=ybar
    dec=write_sae.D.double()
    norms=dec.norm(dim=1)
    unit=dec/norms[:,None]
    qg,rg=unit@unit.T,r.T@r/len(r)
    cross=unit@(y.T@r/len(r))
    hv=torch.from_numpy(sparse.load_npz(codes_path('discovery',block,'z')).toarray()).cuda().double()
    yv=native('discovery',block,'u').double()
    records=[]
    prev=0
    for idx,degree in enumerate(DEGREES):
        take=min(int(WIDTH*degree),len(order))
        if take==prev:
            continue
        subset=order[:take]
        i,j,v,grad,steps=restricted_fit(qg,rg,cross,subset//WIDTH,subset%WIDTH)
        weight=v/(norms[i]*rs[j])
        keep=weight!=0
        A=torch.zeros_like(rg)
        A[i,j]=weight
        bias=ybar-(rbar@A.T)@dec
        mse=float((bias+(hv@A.T)@dec-yv).square().mean())
        path=WEIGHTS/f'pearson_{block}_{idx}.npz'
        np.savez_compressed(path,out=i[keep].cpu().numpy(),src=j[keep].cpu().numpy(),
            weight=weight[keep].cpu().numpy(),bias=bias.cpu().numpy())
        count=int(keep.sum())
        records.append(dict(block=block,router=idx,requested_degree=degree,support_size=take,nonzero=count,
            degree=count/WIDTH,absolute_cutoff=float(corr.flatten()[subset[-1]].abs()),validation_mse=mse,
            relative_normal_residual=grad,iterations=steps,positive=int((weight>0).sum()),sha256=pilot.digest(path)))
        prev=take
        print('correlation',block,degree,steps,mse,flush=True)
    return records


def main():
    torch.set_float32_matmul_precision('highest')
    records=[]
    manifest=read(HERE.parent/'routing_structure/results/manifest.json')
    for block in LAYERS:
        for side in ('z','u'):
            assert pilot.digest(RAW/f'sae_{block}_{side}.pt')==manifest['saes'][f'{block}_{side}']
        saved=RESULTS/f'pearson_{block}.json'
        if saved.exists():
            local=read(saved)
            assert all(pilot.digest(WEIGHTS/f"pearson_{block}_{row['router']}.npz")==row['sha256'] for row in local)
        else:
            local=prepare(block)
            write(saved,local)
        records.extend(local)
    pool=pd.DataFrame(records)
    pool.to_csv(RESULTS/'pearson_candidates.csv',index=False)
    winners=[]
    for block in LAYERS:
        for budget in (1,4,16):
            feasible=pool[(pool.block==block)&(pool.degree<=budget)]
            best=feasible.sort_values(['validation_mse','degree','router']).iloc[0].to_dict()
            winners.append(dict(**best,budget=budget))
    pd.DataFrame(winners).to_csv(RESULTS/'pearson_selections.csv',index=False)


if __name__=='__main__':
    main()
