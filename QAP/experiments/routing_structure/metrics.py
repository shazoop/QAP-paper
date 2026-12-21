"""Directional deletion, empirical neighbor tails and paired activation measurements."""
import numpy as np
import pandas as pd
import torch
from scipy import sparse

from data import N, threshold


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


def compact(counts, focal, features, degrees):
    hits=(counts[features]>=2).toarray()
    active=focal[features]>0
    prob=(hits&active).sum(1)/active.sum(1)
    excess=prob-hits.mean(1)
    capable=degrees[features]>=2
    return dict(raw=prob.mean(),corrected=prob[capable].mean() if capable.any() else np.nan,
                excess=excess.mean(),capable=int(capable.sum()),eligible=len(features))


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


def heat_bins(raw,excess,capable):
    rows=[]
    for name,values,low in [('raw',raw,0),('corrected',raw,0),('excess',excess,-1)]:
        edges=np.arange(low*20,21)/20
        for idx,col in enumerate(values.T):
            if name=='corrected': col=col[capable[:,idx]]
            hist=np.histogram(col,bins=edges)[0]
            assert hist.sum()==len(col)
            rows.append(pd.DataFrame(dict(panel=name,T=idx+1,lower=edges[:-1],upper=edges[1:],
                      count=hist,denominator=len(col),fraction=hist/len(col) if len(col) else np.nan)))
    return pd.concat(rows,ignore_index=True)
