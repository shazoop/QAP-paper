"""Follow-ups A and B1. Use saved observations only. All signs are scored before aggregation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'results'
RUN=HERE.parents[2]/'runs/population_interventions'
KEY=['block','read','write']
BLOCKS=[0,3,9,15,21,27]
COMPRESS={'method':'gzip','mtime':0}


def score(b,edges):
    metadata=edges[edges.block==b].sort_values(KEY).reset_index(drop=True)
    with np.load(RUN/f'block_{b}/observations.npz') as data:
        y,d,f,a,w,clean,edited=[data[k] for k in ('y','edge','full','dose','weight','clean_code','edited_code')]
        n=metadata.source_support.to_numpy()
        for key in KEY:
            np.testing.assert_array_equal(data[key],np.repeat(metadata[key].to_numpy(),n))
    assert (a>0).all() and (d*w<0).all()
    starts=n.cumsum()-n
    blocks=[]
    for subset,mask in [('all',np.ones(len(y),bool)),('inactive',(clean==0)&(edited==0))]:
        count=np.add.reduceat(mask.astype(np.int64),starts)
        assert (count>0).all()
        subset_starts=count.cumsum()-count
        def total(v):
            # Compact before summing to preserve the exact archived reduction order.
            return np.add.reduceat(v[mask],subset_starts)
        frame=metadata.copy()
        frame['subset']=subset
        frame['observations']=count
        frame['zeros']=total(y==0)
        den=total(abs(y))
        frame['denominator']=den
        below=total(y<0)
        frame['decrease_hits']=below
        frame['baseline']=100.*below/count
        for name,p in [('direct',d),('full',f)]:
            hits=total(p*y>0)
            frame[name+'_hits']=hits
            frame[name+'_sign']=100.*hits/count
            frame[name+'_gain']=100.*(hits-below)/count
            num=total(abs(p-y))
            frame[name+'_error']=np.divide(num,den,where=den>0,out=np.full(len(num),np.nan))
        pos=frame.weight>0
        assert (frame.direct_hits[pos]==below[pos]).all()
        assert ((frame.direct_hits+below+frame.zeros)[~pos]==count[~pos]).all()
        blocks.append(frame)
    return pd.concat(blocks,ignore_index=True)


def estimates(edges,metrics):
    """Use the same edge sample for every statistic, pooling blocks for the overall row."""
    result=[]
    assert set(edges.block)==set(BLOCKS)
    assert not edges.duplicated(KEY).any()
    for k in metrics:
        for block in [*BLOCKS,'overall']:
            scores=(edges[k] if block=='overall' else edges.loc[edges.block==block,k]).dropna()
            se=scores.sem(ddof=1)
            q1,med,q3=scores.quantile([.25,.5,.75])
            result.append(dict(metric=k,block=block,n=len(scores),quartile_edges=len(scores),
                               mean=scores.mean(),se=se,ci95=1.96*se,
                               q1=q1,median=med,q3=q3))
    return pd.DataFrame(result)


def main():
    assert json.loads((HERE/'reproduction.json').read_text())['passed']
    metadata=pd.read_csv(HERE/'metadata.csv.gz',float_precision='round_trip')
    edge=pd.concat([score(b,metadata) for b in BLOCKS],ignore_index=True)
    old=pd.read_csv(OLD/'edges.csv.gz',float_precision='round_trip')
    paired=edge.merge(old,on=KEY+['subset'],how='outer',validate='one_to_one',
                      suffixes=('','_old'),indicator=True)
    assert paired._merge.eq('both').all()
    for name in ('observations','full_hits','full_error','full_sign','weight','denominator'):
        np.testing.assert_array_equal(paired[name],paired[name+'_old'])
    for name in ('hits','error','sign'):
        np.testing.assert_array_equal(paired['direct_'+name],paired['edge_'+name])
    all_edges=edge[edge.subset=='all'].set_index(KEY)
    inactive=edge[edge.subset=='inactive'].set_index(KEY)
    pd.testing.assert_index_equal(all_edges.index,inactive.index)
    inactive=inactive.copy()
    for k in ['direct','full']:
        inactive[k+'_change']=inactive[k+'_error']-all_edges[k+'_error']
    inactive=inactive.reset_index()
    all_edges=all_edges.reset_index()
    summaries=[]
    counts=[]
    for name,part in [('all',all_edges),('positive',all_edges[all_edges.weight>0]),
                      ('negative',all_edges[all_edges.weight<0]),('inactive',inactive)]:
        metrics=['baseline','direct_sign','full_sign','direct_gain','full_gain','direct_error','full_error']
        if name=='inactive':
            metrics+=['direct_change','full_change']
        for method in ('direct','full'):
            np.testing.assert_allclose(part[method+'_gain'],part[method+'_sign']-part.baseline,atol=1e-12,rtol=0)
        if name=='positive':
            np.testing.assert_array_equal(part.direct_sign,part.baseline)
        elif name=='negative':
            np.testing.assert_allclose(part.direct_sign+part.baseline,100,atol=1e-12,rtol=0)
        summaries.append(estimates(part,metrics).assign(subset=name))
        for b in [*BLOCKS,'overall']:
            df=part if b=='overall' else part[part.block==b]
            row=dict(block=b,subset=name,reads=len(df[['block','read']].drop_duplicates()),
                     edges=len(df),observations=int(df.observations.sum()),
                     all_observations=int(df.source_support.sum()),zero_denominators=int((df.denominator==0).sum()),
                     zeros=int(df.zeros.sum()))
            row['coverage']=100.*row['observations']/row['all_observations']
            for k in ['direct','full']:
                good=df[k+'_error'].dropna()
                row[k+'_lt1']=int((good<1).sum())
                row[k+'_lt1_pct']=100.*(good<1).mean()
            counts.append(row)
    s=pd.concat(summaries,ignore_index=True)
    for k,source in [('direct','edge'),('full','full')]:
        values=old.pivot(index=KEY,columns='subset',values=source+'_error')
        change=inactive.set_index(KEY)[k+'_change'].sort_index()
        pd.testing.assert_series_equal(change,values.inactive-values['all'],check_names=False,check_exact=True)
    c=pd.DataFrame(counts)
    assert c.zero_denominators.sum()==c.zeros.sum()==0
    coverage=s.merge(c,on=['subset','block'],how='left',validate='many_to_one')
    assert coverage.n.eq(coverage.edges).all()
    s.to_csv(HERE/'estimates.csv',index=False)
    c.to_csv(HERE/'coverage.csv',index=False)
    pd.concat([all_edges,inactive]).to_csv(HERE/'edge_scores.csv.gz',index=False,compression=COMPRESS)
    (HERE/'comparison_checks.json').write_text(json.dumps(dict(
        passed=True,unit='edge',overall='pooled edges',quartile_unit="edge",
        baseline_success='y < 0',positive_direct_equals_baseline=True,
        negative_direct_plus_baseline_equals_nonzero=True,
        learned_scores_match_original=True,paired_change_verified=True,
        edge_rows=len(edge)),indent=2)+'\n')
    print(s.pivot(index=['subset','block'],columns='metric',values='mean').round(4).to_string())


if __name__=='__main__':
    main()
