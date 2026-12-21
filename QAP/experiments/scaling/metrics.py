from common import WIDTH, FIT
"""Directional deletion, empirical neighbor tails and paired activation measurements."""
import numpy as np
import pandas as pd
import torch
from scipy import sparse




def deletion_delta(residual_projection, signed_step):
    return 2*residual_projection*signed_step+signed_step**2


def deletion_table(h, y, decoder, A, bias, keep_src, keep_dst):
    pred=bias+(h@A.T)@decoder
    error=y-pred
    norm=decoder.norm(dim=1)
    assert (norm>0).all()
    unit=decoder/norm[:,None]
    # Sum the two terms over all positions: inactive positions add exactly zero.
    cross=(error@unit.T).T@h
    second=h.square().sum(0)
    support=(h>0).sum(0)
    i,j=torch.where(A!=0)
    eligible=torch.as_tensor(keep_src,device=h.device)[j] & torch.as_tensor(keep_dst,device=h.device)[i]
    i,j=i[eligible],j[eligible]
    signed=norm[i]*A[i,j]
    delta=(2*cross[i,j]*signed+second[j]*signed.square())/support[j]
    assert torch.isfinite(delta).all()
    # Explicitly zero a weight and re-run the frozen predictor for both signs.
    for sign in (-1,1):
        found=torch.where(A[i,j]*sign>0)[0]
        if not len(found):continue
        idx=found[0]; dest=i[idx]; src=j[idx]
        active=torch.where(h[:,src]>0)[0]
        inactive=torch.where(h[:,src]==0)[0][:8]
        pos=torch.cat([active,inactive])
        alt=A.clone()
        alt[dest,src]=0.
        altered=bias+(h[pos]@alt.T)@decoder
        if len(inactive):torch.testing.assert_close(altered[len(active):],pred[inactive],rtol=1e-10,atol=1e-10)
        old=(error[active]@unit[dest]).square()
        new=((y[active]-altered[:len(active)])@unit[dest]).square()
        torch.testing.assert_close((new-old).mean(),delta[idx],atol=1e-9,rtol=1e-8)
    return pd.DataFrame(dict(read=j.cpu(),write=i.cpu(),weight=A[i,j].cpu(),source_support=support[j].cpu(),
                             column_norm=norm[i].cpu(),D=delta.cpu())),float(error.square().mean())


PAIR_MINIMUM = 10


def pair_metrics(n,n1,n2,joint,minimum):
    assert max(0,n1+n2-n)<=joint<=min(n1,n2)
    if min(n1,n2)<minimum:return np.nan,np.nan,np.nan
    return 1-joint/min(n1,n2),min(n1,n2)/n,joint/n


def score_pairs(ranks, features, focal, neighbor, high, min_support, full):
    minimum=PAIR_MINIMUM
    rows=[]
    for f in features:
        r=ranks.loc[f]
        j,k=int(r.j1),int(r.j2)
        mask=focal[f]>0
        if high is not None: mask &= focal[f]>=high[f]
        n=int(mask.sum())
        row=dict(feature=f,degree=int(r.degree),neighbor_minimum=minimum,val_n=int(r.val_n),j1=j,j2=k,val_n1=int(r.val_n1),
                 val_n2=int(r.val_n2),val_p1=r.val_p1,val_p2=r.val_p2,n=n,n1=np.nan,n2=np.nan,
                 joint=np.nan,E=np.nan,x=np.nan,y=np.nan,retained=False)
        if j<0:
            reason='degree below two' if r.degree<2 else 'absent on validation'
        else:
            left=neighbor[j,mask]>0
            right=neighbor[k,mask]>0
            n1,n2=int(left.sum()),int(right.sum())
            row.update(n1=n1,n2=n2)
            reason='high-read support' if n<min_support else 'neighbor support' if min(n1,n2)<minimum else ''
            if full:
                joint=int((left&right).sum())
                e,x,y=pair_metrics(n,n1,n2,joint,minimum)
                row['joint']=joint
                if not reason:row.update(E=e,x=x,y=y)
            row['retained']=not reason
        rows.append(dict(**row,reason=reason))
    return pd.DataFrame(rows)


def neighbor_counts(graph, native_neighbors):
    # Each row sums binary feature incidence at every token; TopK limits the count to 16.
    indicators=sparse.csr_matrix(native_neighbors>0,dtype=np.int16)
    return (graph@indicators).tocsr()


def tails(counts, focal, features, degrees):
    max_t=max(2,int(degrees[features].max()))
    size=len(features)
    thresholds=np.arange(1,max_t+1)
    raw=np.zeros((size,max_t)); excess=np.zeros_like(raw)
    capable=degrees[features,None]>=thresholds
    detail=[]
    for k,f in enumerate(features):
        n=int((focal[f]>0).sum())
        d=degrees[f]
        if not d:continue
        series=counts.getrow(f).toarray().ravel()
        cond=np.bincount(series[focal[f]>0],minlength=d+1)[1:][::-1].cumsum()[::-1]
        bg=np.bincount(series,minlength=d+1)[1:][::-1].cumsum()[::-1]
        assert len(cond)==d and np.all(np.diff(cond)<=0) and np.all(np.diff(bg)<=0)
        raw[k,:d]=cond/n
        excess[k,:d]=raw[k,:d]-bg/len(series)
        detail.append(pd.DataFrame(dict(feature=f,degree=d,support=n,T=thresholds[:d],active_hits=cond,
                 all_hits=bg,conditional=raw[k,:d],background=bg/len(series),excess=excess[k,:d],corrected_eligible=True)))
    denom=capable.sum(0)
    assert np.all(np.diff(denom)<=0) and np.all(raw[~capable]==0) and np.all(excess[~capable]==0)
    corrected=np.divide(raw.sum(0),denom,out=np.full(max_t,np.nan),where=denom>0)
    summary=pd.DataFrame(dict(T=thresholds,eligible=size,capable=denom,raw=raw.mean(0),corrected=corrected,
                              excess=excess.mean(0)))
    return pd.concat(detail,ignore_index=True) if detail else pd.DataFrame(),summary,(raw,excess,capable)



ORIENTATIONS = ('out','in')


def weights(layer, index):
    with np.load(FIT/f'A_{layer}_{index}.npz') as table:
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


